"""GAAMA-TQ: build one GAAMA memory per LongMemEval question (the unchanged GAAMA ingestion).

    python run_build.py --data longmemeval_s_cleaned.json --ids split_pilot.json \
        --store-dir <drive>/ltm/<build_id> --work-dir /content/work/<build_id> --procs 3

For each question id: ingest its whole haystack into a fresh DB in --work-dir/<qid>,
run sdk.create() with GAAMA's chunking, then copy memory.sqlite + blobs/ to
--store-dir/<qid>/ and write build_meta.json there LAST (marks the build complete:
seconds, chunk estimate, node/edge counts, LLM + embedding token usage, cost estimate).

Resumable: questions whose build_meta.json exists in --store-dir are skipped; a
half-built question is rebuilt from scratch. Built graphs are never modified by the
QA runner (it works on copies), so the same store serves every retrieval-side arm
(C1, ablations) and can be the input of a post-hoc C2 consolidation pass. A
write-time C2 would use its own --store-dir (a different build_id).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from lme_common import (
    BUILD_META, DB_NAME, EMBEDDING_MODEL, LLM_MODEL, LLM_PROVIDER, EMBEDDING_PROVIDER,
    MAX_TOKENS_PER_CHUNK, USER_ID, db_counts, estimate_chunks, haystack_to_events, load_dataset,
    load_ids, sqlite_copy, write_json_atomic,
)


def build_one(item: dict, work_root: str, store_root: str, llm_model: str) -> dict:
    import logging
    logging.basicConfig(level=logging.WARNING)
    from gaama.services.interfaces import CreateOptions
    from tq_usage import sdk_usage
    from lme_common import make_sdk

    qid = item["question_id"]
    work = Path(work_root) / qid
    store = Path(store_root) / qid
    if work.exists():
        shutil.rmtree(work)
    t0 = time.time()
    sdk = make_sdk(work, llm_model=llm_model)
    events = haystack_to_events(item)
    sdk.ingest(events)
    sdk.create(CreateOptions(user_id=USER_ID, task_id=qid, max_tokens_per_chunk=MAX_TOKENS_PER_CHUNK))
    secs = time.time() - t0
    usage = sdk_usage(sdk, llm_model, EMBEDDING_MODEL)

    if store.exists():
        shutil.rmtree(store)
    sqlite_copy(work / DB_NAME, store / DB_NAME)
    if (work / "blobs").exists():
        shutil.copytree(work / "blobs", store / "blobs")
    meta = {
        "question_id": qid, "question_type": item["question_type"],
        "built_utc": datetime.now(timezone.utc).isoformat(), "seconds": round(secs, 1),
        "sessions": len(item["haystack_sessions"]), "events": len(events),
        "chunks_est": estimate_chunks(events), "db_counts": db_counts(store / DB_NAME),
        "llm_provider": LLM_PROVIDER, "embedding_provider": EMBEDDING_PROVIDER,
        "usage": usage,
    }
    write_json_atomic(store / BUILD_META, meta)   # last: marks completion
    shutil.rmtree(work, ignore_errors=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ids", type=Path, required=True, help="split_*.json or a JSON list of question_ids")
    ap.add_argument("--store-dir", type=Path, required=True, help="durable (Drive) store of built graphs")
    ap.add_argument("--work-dir", type=Path, required=True, help="fast local scratch")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--llm-model", default=LLM_MODEL)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-retries", type=int, default=8,
                    help="openai client retries per API call (429/5xx/timeouts, exponential backoff, Retry-After)")
    ap.add_argument("--timeout", type=float, default=180.0, help="seconds per API call before retry")
    ap.add_argument("--question-retries", type=int, default=1,
                    help="rebuild a failed question this many times (from scratch) before giving up")
    ap.add_argument("--stop-after-hours", type=float, default=None,
                    help="start no new question after this many hours (running ones finish); "
                         "use to end cleanly before a Colab session limit, rerun to resume")
    args = ap.parse_args()
    # Child processes are forked after this, so they inherit the settings.
    os.environ["GAAMA_OPENAI_MAX_RETRIES"] = str(args.max_retries)
    os.environ["GAAMA_OPENAI_TIMEOUT"] = str(args.timeout)

    ids = load_ids(args.ids)[: args.limit] if args.limit else load_ids(args.ids)
    by_id = {it["question_id"]: it for it in load_dataset(args.data)}
    missing = [q for q in ids if q not in by_id]
    if missing:
        raise SystemExit(f"ids not in dataset: {missing[:5]}")
    todo = [q for q in ids if not (args.store_dir / q / BUILD_META).exists()]
    print(f"{len(ids)} questions, {len(ids) - len(todo)} already built, {len(todo)} to build "
          f"(procs={args.procs}, llm={args.llm_model}@{LLM_PROVIDER}, emb={EMBEDDING_MODEL}@{EMBEDDING_PROVIDER})",
          flush=True)
    args.store_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    failed, stopped_early = [], []
    t0 = time.time()
    deadline = t0 + args.stop_after_hours * 3600 if args.stop_after_hours else None
    queue = list(todo)
    tries = {q: 0 for q in todo}
    n = 0
    # Lazy submission: at most --procs questions in flight, so the deadline and retries can act.
    with ProcessPoolExecutor(max_workers=args.procs) as pool:
        futs = {}

        def refill():
            while queue and len(futs) < args.procs:
                if deadline and time.time() > deadline:
                    stopped_early.extend(queue)
                    queue.clear()
                    return
                q = queue.pop(0)
                tries[q] += 1
                futs[pool.submit(build_one, by_id[q], str(args.work_dir), str(args.store_dir),
                                 args.llm_model)] = q

        refill()
        while futs:
            f = next(as_completed(list(futs)))
            q = futs.pop(f)
            try:
                m = f.result()
                n += 1
                u = m["usage"]
                cost = (u.get("llm_cost_usd_est") or 0) + (u.get("embedding_cost_usd_est") or 0)
                print(f"[{n}/{len(todo)}] {q} ({m['question_type']}): {m['seconds']:.0f}s, "
                      f"{m['chunks_est']} chunks, {m['db_counts']['nodes']} nodes, "
                      f"llm {u['llm']['prompt_tokens'] if u['llm'] else '?'} in / "
                      f"{u['llm']['completion_tokens'] if u['llm'] else '?'} out, est ${cost:.4f}", flush=True)
            except Exception:
                if tries[q] <= args.question_retries:
                    queue.append(q)
                    print(f"RETRY {q} (attempt {tries[q] + 1})\n{traceback.format_exc()}", flush=True)
                else:
                    failed.append(q)
                    print(f"FAILED {q} after {tries[q]} attempts\n{traceback.format_exc()}", flush=True)
            refill()
    if stopped_early:
        print(f"--stop-after-hours reached: {len(stopped_early)} questions not started; rerun to resume",
              flush=True)

    # Aggregate every completed build in the store (also those from earlier sessions).
    metas = [json.loads((args.store_dir / q / BUILD_META).read_text()) for q in ids
             if (args.store_dir / q / BUILD_META).exists()]
    agg = {"n_built": len(metas), "n_requested": len(ids), "failed": failed,
           "not_started_deadline": len(stopped_early), "procs": args.procs,
           "wall_seconds_this_session": round(time.time() - t0, 1)}
    if metas:
        agg["seconds_total"] = round(sum(m["seconds"] for m in metas), 1)
        agg["chunks_total"] = sum(m["chunks_est"] for m in metas)
        agg["llm_prompt_tokens"] = sum((m["usage"]["llm"] or {}).get("prompt_tokens", 0) for m in metas)
        agg["llm_completion_tokens"] = sum((m["usage"]["llm"] or {}).get("completion_tokens", 0) for m in metas)
        agg["embedding_tokens"] = sum((m["usage"]["embedding"] or {}).get("prompt_tokens", 0) for m in metas)
        agg["cost_usd_est"] = round(sum((m["usage"].get("llm_cost_usd_est") or 0)
                                        + (m["usage"].get("embedding_cost_usd_est") or 0) for m in metas), 4)
        agg["per_chunk"] = {
            "seconds": round(agg["seconds_total"] / max(1, agg["chunks_total"]), 2),
            "llm_prompt_tokens": round(agg["llm_prompt_tokens"] / max(1, agg["chunks_total"]), 1),
            "llm_completion_tokens": round(agg["llm_completion_tokens"] / max(1, agg["chunks_total"]), 1),
            "cost_usd_est": round(agg["cost_usd_est"] / max(1, agg["chunks_total"]), 6),
        }
    write_json_atomic(args.store_dir / f"build_summary_{args.ids.stem}.json", agg)
    print(json.dumps(agg, indent=2))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
