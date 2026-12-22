"""Pass 1 of the GRAFT-R harness, standalone, at any PPR weight.

Replays ONLY the pre-repair arm of run_graft_react.py: live gaama retrieval on
the frozen pre-GRAFT concept graph -> 1,000-word trim -> PLAIN answer_from_memory
-> fractional-coverage judge vs gold. No self-flag/triage call (it does not enter
the pass-1 score), no ReAct repair, no pass 3, and nothing is ever written to the
graph.

Reference: the 2026-09-12 run's recorded pass-1 baseline at w_ppr=0.1 was
0.7908 over 1,540 questions (cat1 .7241 / cat2 .7425 / cat3 .4697 / cat4 .8682).

    python run_pass1_only.py --ppr 0.0                       # the ppr=0 arm
    python run_pass1_only.py --ppr 0.1                       # noise-matched control
    python run_pass1_only.py --ppr 0.0 --samples conv-26 --max-q 5   # smoke test

The work DB is a fresh sqlite backup of the pre-GRAFT source; the source and the
archived graft_react work DBs are never opened for writing.
"""
from __future__ import annotations
import logging

import argparse
import json
import os
import re
import sqlite3
import statistics
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

_LOC = Path(__file__).resolve().parent
sys.path.insert(0, str(_LOC.parent.parent.parent))
sys.path.insert(0, str(_LOC))

from config import (  # noqa: E402
    PPR_BUDGET, PPR_SIM_WEIGHT, PPR_EXPANSION_DEPTH,
    MAX_MEMORY_WORDS, CATEGORY_NAMES, DATA_PATH, SAMPLE_IDS, LLM_MODEL, EVAL_MODEL,
    LLM_PROVIDER, EMBEDDING_PROVIDER, EMBEDDING_MODEL,
)
from run_graft_react import _make_sdk, DB_NAME, AGENT_ID, USER_ID, DEFAULT_SOURCE_DB  # noqa: E402
from locomo_eval import load_dataset, _trim_memory_pack, _compute_hypothesis_reward  # noqa: E402
from gaama.services import answer_from_memory  # noqa: E402
from gaama.core import QueryFilters  # noqa: E402
from gaama.config.settings import LLMSettings  # noqa: E402
from gaama.adapters.openai_llm import OpenAILLMAdapter  # noqa: E402

# Library progress (graph construction, retries) is emitted via logging.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

# Recorded pass-1 baseline of the 2026-09-12 graft_react run (w_ppr=0.1).
REFERENCE = {
    "overall": 0.7908, "n": 1540,
    "by_category": {"cat1_factual": 0.7241, "cat2_temporal": 0.7425,
                    "cat3_inference": 0.4697, "cat4_detailed": 0.8682},
}


class RetryingLLM:
    """Same 429 handling as gaama_belief_e2e.py so long runs survive rate limits."""

    def __init__(self, inner, max_retries: int = 40):
        self._inner = inner
        self._max = max_retries

    def complete(self, prompt, **kw):
        delay = 1.0
        for _ in range(self._max):
            try:
                return self._inner.complete(prompt, **kw)
            except Exception as e:
                m = str(e)
                if "429" in m or "rate_limit" in m.lower():
                    mm = re.search(r"try again in ([0-9.]+)(ms|s)", m)
                    if mm:
                        w = float(mm.group(1))
                        w = w / 1000 if mm.group(2) == "ms" else w
                        time.sleep(min(max(w, 0.4), 30) + 0.3)
                    else:
                        time.sleep(delay)
                        delay = min(delay * 2, 30)
                    continue
                raise
        raise RuntimeError("rate-limit retries exhausted")

    def __getattr__(self, n):
        return getattr(self._inner, n)


def _prepare_db(work_dir: Path, source_db: Path, reuse: bool) -> Path:
    work_db = work_dir / DB_NAME
    (work_dir / "blobs").mkdir(parents=True, exist_ok=True)
    if work_db.exists() and reuse:
        print(f"reusing existing work DB {work_db}", flush=True)
        return work_db
    if not source_db.exists():
        raise FileNotFoundError(f"Source DB not found: {source_db}")
    print(f"copying pre-GRAFT DB {source_db} -> {work_db}", flush=True)
    t0 = time.time()
    src = sqlite3.connect(str(source_db))
    dst = sqlite3.connect(str(work_db))
    src.backup(dst)
    src.close()
    dst.close()
    print(f"  copied in {time.time() - t0:.1f}s", flush=True)
    return work_db


def _db_counts(db_path: Path) -> Dict[str, int]:
    con = sqlite3.connect(str(db_path))
    try:
        cur = con.cursor()
        nodes = cur.execute("SELECT count(*) FROM nodes").fetchone()[0]
        edges = cur.execute("SELECT count(*) FROM edges").fetchone()[0]
        graftr = cur.execute(
            "SELECT count(*) FROM nodes WHERE node_id LIKE 'fact-graftr-%'"
        ).fetchone()[0]
        return {"nodes": nodes, "edges": edges, "graftr_facts": graftr}
    finally:
        con.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppr", type=float, default=0.0, help="w_ppr (the 2026-09-12 run used 0.1)")
    ap.add_argument("--sim", type=float, default=PPR_SIM_WEIGHT)
    ap.add_argument("--samples", nargs="*", default=None)
    ap.add_argument("--max-q", type=int, default=None, help="Cap questions per conversation")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--db-dir", type=Path, default=None,
                    help="Work dir for the DB copy (default: data/pass1_only/<tag>)")
    ap.add_argument("--source-db", type=Path, default=DEFAULT_SOURCE_DB)
    ap.add_argument("--reuse-db", action="store_true", help="Skip the copy if the work DB exists")
    ap.add_argument("--belief", choices=["on", "off"], default="on")
    ap.add_argument("--semantic-only", action="store_true",
                    help="Pure KNN retrieval: no graph expansion, no PPR "
                         "(--ppr/--sim are inert on this path). The paper's Semantic arm.")
    args = ap.parse_args()

    os.environ["GAAMA_USE_NODE_BELIEF"] = "1" if args.belief == "on" else "0"

    samples = args.samples or SAMPLE_IDS
    tag = ("semantic" if args.semantic_only else f"ppr{args.ppr:g}")
    tag += "" if args.belief == "on" else "_beliefoff"
    work_dir = args.db_dir or (_LOC / "data" / "pass1_only" / tag)
    out_dir = args.out or (_LOC / "data" / "pass1_only" / tag)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 74)
    mode = ("SEMANTIC-ONLY (KNN, no expansion, no PPR)" if args.semantic_only
            else f"@ w_ppr={args.ppr} w_sim={args.sim}")
    print(f"GRAFT-R PASS 1 ONLY (pre-repair) {mode}")
    print(f"  source DB: {args.source_db}")
    print(f"  work DB:   {work_dir / DB_NAME}")
    print(f"  budget:    {PPR_BUDGET.max_facts}F/{PPR_BUDGET.max_reflections}R/"
          f"{PPR_BUDGET.max_episodes}E  depth={PPR_EXPANSION_DEPTH}")
    print(f"  words:     {MAX_MEMORY_WORDS}   belief={args.belief}   semantic_only={args.semantic_only}")
    print(f"  models:    answer {LLM_MODEL} / judge {EVAL_MODEL} (temp 0)  "
          f"provider={LLM_PROVIDER} embed={EMBEDDING_MODEL}@{EMBEDDING_PROVIDER}")
    print(f"  samples:   {len(samples)}   max_q/conv={args.max_q}   workers={args.workers}")
    print("=" * 74, flush=True)

    work_db = _prepare_db(work_dir, args.source_db, args.reuse_db)
    counts = _db_counts(work_db)
    print(f"work DB: {counts['nodes']} nodes, {counts['edges']} edges, "
          f"{counts['graftr_facts']} graftr facts (must be 0)", flush=True)
    if counts["graftr_facts"] != 0:
        raise SystemExit("work DB already contains GRAFT edits -- not a pre-repair graph")

    sdk = _make_sdk(work_dir)
    llm = RetryingLLM(OpenAILLMAdapter(LLMSettings(
        provider=LLM_PROVIDER, model=LLM_MODEL, api_key_env=None, max_tokens=16000)))

    dataset = load_dataset(DATA_PATH)
    items: List[Dict[str, Any]] = []
    for conv in samples:
        sample = next((it for it in dataset if it.get("sample_id") == conv), None)
        if sample is None:
            print(f"  WARNING: {conv} not in dataset, skipping")
            continue
        filt = QueryFilters(agent_id=AGENT_ID, user_id=USER_ID, task_id=conv)
        qa_list = [qa for qa in sample.get("qa", [])
                   if qa.get("category") in CATEGORY_NAMES and qa.get("answer")]
        if args.max_q is not None:
            qa_list = qa_list[:args.max_q]
        for q_idx, qa in enumerate(qa_list):
            items.append({"sample_id": conv, "question_idx": q_idx,
                          "category": qa["category"],
                          "question_type": CATEGORY_NAMES[qa["category"]],
                          "question": qa["question"], "gold": str(qa["answer"]),
                          "filters": filt})
    print(f"{len(items)} questions queued\n", flush=True)

    def _one(it: Dict[str, Any]) -> Dict[str, Any]:
        base = {k: v for k, v in it.items() if k != "filters"}
        pack = sdk.retrieve(
            it["question"], filters=it["filters"], budget=PPR_BUDGET, sources="ltm",
            ppr_score_weight=args.ppr, sim_score_weight=args.sim,
            semantic_only=args.semantic_only, expansion_depth=PPR_EXPANSION_DEPTH,
            max_memory_words=MAX_MEMORY_WORDS,
        )
        pack = _trim_memory_pack(pack, MAX_MEMORY_WORDS, budget=PPR_BUDGET)
        mem = pack.to_text(include_citations=False).strip()
        if not mem:
            return {**base, "hypothesis": "", "reward": 0.0,
                    "justification": "empty memory", "memory_words": 0}
        hyp = answer_from_memory(it["question"], pack, llm=llm, model=LLM_MODEL, temperature=0)
        judged = _compute_hypothesis_reward(
            it["question"], it["gold"], hyp, llm, llm_model=EVAL_MODEL, temperature=0)
        return {**base, "hypothesis": hyp, "reward": float(judged["reward"]),
                "justification": judged.get("justification", ""),
                "memory_words": len(mem.split())}

    results: List[Dict[str, Any]] = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_one, it) for it in items]
        for n, f in enumerate(as_completed(futs), start=1):
            results.append(f.result())
            if n % 50 == 0 or n == len(futs):
                print(f"  {n}/{len(futs)} ({time.time() - t0:.0f}s)", flush=True)
    elapsed = time.time() - t0

    results.sort(key=lambda r: (r["sample_id"], r["question_idx"]))
    bycat: Dict[str, List[float]] = defaultdict(list)
    byconv: Dict[str, List[float]] = defaultdict(list)
    for r in results:
        bycat[r["question_type"]].append(r["reward"])
        byconv[r["sample_id"]].append(r["reward"])
    overall = statistics.mean(r["reward"] for r in results) if results else 0.0

    summary = {
        "run": "graft_react pass-1 only (pre-repair)",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "ppr_score_weight": args.ppr, "sim_score_weight": args.sim,
            "semantic_only": args.semantic_only,
            "expansion_depth": PPR_EXPANSION_DEPTH,
            "budget": {"facts": PPR_BUDGET.max_facts,
                       "reflections": PPR_BUDGET.max_reflections,
                       "episodes": PPR_BUDGET.max_episodes},
            "max_memory_words": MAX_MEMORY_WORDS, "belief": args.belief,
            "llm_model": LLM_MODEL, "eval_model": EVAL_MODEL, "temperature": 0,
            "llm_provider": LLM_PROVIDER, "embedding_provider": EMBEDDING_PROVIDER,
            "embedding_model": EMBEDDING_MODEL,
            "openrouter_upstream": (os.environ.get("GAAMA_OPENROUTER_PROVIDER", "openai")
                                    if "openrouter" in (LLM_PROVIDER, EMBEDDING_PROVIDER) else None),
            "llm_usage": llm.usage_snapshot(),
            "source_db": str(args.source_db), "work_db": str(work_db),
            "db_counts": counts, "samples": samples,
            "max_questions_per_conv": args.max_q,
        },
        "n": len(results), "overall": overall, "elapsed_sec": round(elapsed, 1),
        "by_category": {c: {"mean": statistics.mean(v), "n": len(v)}
                        for c, v in sorted(bycat.items())},
        "by_conversation": {c: {"mean": statistics.mean(v), "n": len(v)}
                            for c, v in sorted(byconv.items())},
        "reference_pass1_ppr0.1": REFERENCE,
    }
    (out_dir / "results.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n", encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n=== PASS 1 {mode} ===")
    print(f"overall = {overall:.4f}  (n={len(results)}, {elapsed:.0f}s)")
    for c in sorted(bycat):
        ref = REFERENCE["by_category"].get(c)
        d = (f"   ref(ppr=0.1) {ref:.4f}  delta "
             f"{100 * (statistics.mean(bycat[c]) - ref):+.2f} pp") if ref else ""
        print(f"  {c}: {statistics.mean(bycat[c]):.4f} (n={len(bycat[c])}){d}")
    print(f"\nrecorded pass-1 baseline @ ppr=0.1 = {REFERENCE['overall']:.4f} (n={REFERENCE['n']})")
    print(f"delta vs that run = {100 * (overall - REFERENCE['overall']):+.2f} pp")
    print(f"written to {out_dir}")


if __name__ == "__main__":
    main()
