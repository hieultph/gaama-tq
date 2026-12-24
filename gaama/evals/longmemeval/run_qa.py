"""GAAMA-TQ: answer + judge LongMemEval questions on graphs built by run_build.py.

    python run_qa.py --data longmemeval_s_cleaned.json --ids split_pilot.json \
        --store-dir <drive>/ltm/<build_id> --work-dir /content/work/qa --out-dir <drive>/results/<run>/<arm> \
        --ppr 0.1 --belief on --judges gaama,official --official-eval /content/LongMemEval/src/evaluation/evaluate_qa.py

Per question (same retrieval as evals/locomo/run_pass1_only.py):
  copy the built DB -> retrieve (PPR budget 60F/20R/80E, depth 2) -> 1,000-word trim ->
  answer_from_memory (gpt-4o-mini, temp 0) -> judges:
    * gaama:    GAAMA's fractional-coverage judge (gpt-4o-mini), same as LoCoMo
    * official: LongMemEval's own per-type yes/no prompt (get_anscheck_prompt imported from the
                official evaluate_qa.py), judge gpt-4o-2024-08-06, temp 0, max 10 tokens.
The question date is appended to the question for ANSWERING only (retrieval uses the raw
question), because LongMemEval temporal questions are relative to it ("how many days ago").
Use --date-in-answer off to disable.

Writes --out-dir/results.jsonl incrementally (resumable: done question_ids are skipped),
--out-dir/hypotheses.jsonl (official format: question_id, hypothesis) and summary.json with
per-type scores and token usage/cost per role (answer, judge_gaama, judge_official).
"""
from __future__ import annotations

import argparse
import importlib.util
import shutil
import json
import os
import re
import statistics
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from lme_common import (
    AGENT_ID, DB_NAME, EMBEDDING_MODEL, EMBEDDING_PROVIDER, EVAL_MODEL, LLM_MODEL, LLM_PROVIDER,
    MAX_MEMORY_WORDS, PPR_BUDGET, PPR_EXPANSION_DEPTH, PPR_SIM_WEIGHT, USER_ID,
    copy_tree_fresh, is_abstention, load_dataset, load_ids, make_sdk, write_json_atomic,
)
from locomo_eval import _compute_hypothesis_reward, _trim_memory_pack  # evals/locomo
from gaama.adapters.openai_llm import OpenAILLMAdapter
from gaama.config.settings import LLMSettings
from gaama.core import QueryFilters
from gaama.services import answer_from_memory
from tq_usage import llm_cost

OFFICIAL_JUDGE_DEFAULT = "gpt-4o-2024-08-06"   # = 'gpt-4o' in LongMemEval's evaluate_qa.py model_zoo


class RetryingLLM:
    """Same 429 handling as run_pass1_only.RetryingLLM."""

    def __init__(self, inner, max_retries: int = 40):
        self._inner, self._max = inner, max_retries

    def complete(self, prompt, **kw):
        delay = 1.0
        for _ in range(self._max):
            try:
                return self._inner.complete(prompt, **kw)
            except Exception as e:
                m = str(e)
                if "429" in m or "rate_limit" in m.lower() or "502" in m or "503" in m:
                    mm = re.search(r"try again in ([0-9.]+)(ms|s)", m)
                    w = (float(mm.group(1)) / (1000 if mm.group(2) == "ms" else 1)) if mm else delay
                    time.sleep(min(max(w, 0.4), 30) + 0.3)
                    delay = min(delay * 2, 30)
                    continue
                raise
        raise RuntimeError("rate-limit retries exhausted")

    def __getattr__(self, n):
        return getattr(self._inner, n)


def _llm(model: str) -> RetryingLLM:
    return RetryingLLM(OpenAILLMAdapter(LLMSettings(
        provider=LLM_PROVIDER, model=model, api_key_env=None, max_tokens=16000)))


def _load_official_prompt(path: Path):
    """Import get_anscheck_prompt from LongMemEval's evaluate_qa.py (needs tqdm, backoff, numpy, openai)."""
    spec = importlib.util.spec_from_file_location("lme_evaluate_qa", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)   # top level only defines model_zoo + functions
    return mod.get_anscheck_prompt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ids", type=Path, required=True)
    ap.add_argument("--store-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--ppr", type=float, default=0.1)
    ap.add_argument("--sim", type=float, default=PPR_SIM_WEIGHT)
    ap.add_argument("--belief", choices=["on", "off"], default="on")
    ap.add_argument("--semantic-only", action="store_true")
    ap.add_argument("--date-in-answer", choices=["on", "off"], default="on")
    ap.add_argument("--judges", default="gaama,official")
    ap.add_argument("--official-eval", type=Path, default=None, help="path to LongMemEval src/evaluation/evaluate_qa.py")
    ap.add_argument("--official-judge-model", default=OFFICIAL_JUDGE_DEFAULT)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    os.environ["GAAMA_USE_NODE_BELIEF"] = "1" if args.belief == "on" else "0"
    judges = [j.strip() for j in args.judges.split(",") if j.strip()]
    get_prompt = None
    if "official" in judges:
        if not args.official_eval or not args.official_eval.exists():
            raise SystemExit("--official-eval must point to LongMemEval's evaluate_qa.py")
        get_prompt = _load_official_prompt(args.official_eval)

    ids = load_ids(args.ids)
    by_id = {it["question_id"]: it for it in load_dataset(args.data)}
    not_built = [q for q in ids if not (args.store_dir / q / "build_meta.json").exists()]
    if not_built:
        raise SystemExit(f"{len(not_built)} questions not built yet, e.g. {not_built[:3]} (run run_build.py)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    res_path = args.out_dir / "results.jsonl"
    done = {}
    if res_path.exists():
        for line in res_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["question_id"]] = r
    todo = [q for q in ids if q not in done]
    print(f"{len(ids)} questions, {len(done)} done, {len(todo)} to run | answer {LLM_MODEL} judge(gaama) "
          f"{EVAL_MODEL} judge(official) {args.official_judge_model} @ {LLM_PROVIDER} | ppr={args.ppr} "
          f"belief={args.belief} semantic_only={args.semantic_only} date_in_answer={args.date_in_answer}", flush=True)

    answer_llm, judge_llm, official_llm = _llm(LLM_MODEL), _llm(EVAL_MODEL), _llm(args.official_judge_model)
    lock = threading.Lock()

    def one(qid: str) -> dict:
        it = by_id[qid]
        work = args.work_dir / qid
        copy_tree_fresh(args.store_dir / qid, work)          # never touch the stored graph
        sdk = make_sdk(work)
        filt = QueryFilters(agent_id=AGENT_ID, user_id=USER_ID, task_id=qid)
        pack = sdk.retrieve(it["question"], filters=filt, budget=PPR_BUDGET, sources="ltm",
                            ppr_score_weight=args.ppr, sim_score_weight=args.sim,
                            semantic_only=args.semantic_only, expansion_depth=PPR_EXPANSION_DEPTH,
                            max_memory_words=MAX_MEMORY_WORDS)
        pack = _trim_memory_pack(pack, MAX_MEMORY_WORDS, budget=PPR_BUDGET)
        mem = pack.to_text(include_citations=False).strip()
        q_ans = it["question"]
        if args.date_in_answer == "on" and it.get("question_date"):
            q_ans = f"{it['question']}\n(Current date: {it['question_date']})"
        hyp = answer_from_memory(q_ans, pack, llm=answer_llm, model=LLM_MODEL, temperature=0) if mem else ""
        row = {"question_id": qid, "question_type": it["question_type"], "abstention": is_abstention(qid),
               "question": it["question"], "question_date": it.get("question_date", ""),
               "gold": str(it["answer"]), "hypothesis": hyp, "memory_words": len(mem.split()),
               "memory": mem}  # retrieved context, kept for error analysis
        if "gaama" in judges:
            j = _compute_hypothesis_reward(it["question"], str(it["answer"]), hyp, judge_llm,
                                           llm_model=EVAL_MODEL, temperature=0)
            row["reward_gaama"] = float(j["reward"])
            row["justification_gaama"] = j.get("justification", "")
        if "official" in judges:
            prompt = get_prompt(it["question_type"], it["question"], str(it["answer"]), hyp,
                                abstention=is_abstention(qid))
            out = official_llm.complete(prompt, max_tokens=10, model=args.official_judge_model, temperature=0)
            row["label_official"] = "yes" in (out or "").lower()
            row["raw_official"] = out
        shutil.rmtree(work, ignore_errors=True)
        with lock:
            with res_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    t0 = time.time()
    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(one, q): q for q in todo}
        for n, f in enumerate(as_completed(futs), 1):
            try:
                r = f.result()
            except Exception as e:   # keep going; a rerun retries only the failed ones
                failed.append(futs[f])
                print(f"  [{n}/{len(todo)}] FAILED {futs[f]}: {e!r}", flush=True)
                continue
            done[r["question_id"]] = r
            print(f"  [{n}/{len(todo)}] {r['question_id']} ({r['question_type']}) "
                  f"gaama={r.get('reward_gaama')} official={r.get('label_official')}", flush=True)
    elapsed = time.time() - t0

    rows = [done[q] for q in ids if q in done]
    (args.out_dir / "hypotheses.jsonl").write_text(
        "\n".join(json.dumps({"question_id": r["question_id"], "hypothesis": r["hypothesis"]}) for r in rows) + "\n",
        encoding="utf-8")

    def agg(key, cast=float):
        vals = [cast(r[key]) for r in rows if key in r]
        if not vals:
            return None
        by_t = defaultdict(list)
        for r in rows:
            if key in r:
                by_t[r["question_type"] + ("_abs" if r["abstention"] else "")].append(cast(r[key]))
        return {"mean": round(100 * statistics.fmean(vals), 2), "n": len(vals),
                "by_type": {t: {"mean": round(100 * statistics.fmean(v), 2), "n": len(v)} for t, v in sorted(by_t.items())}}

    def judge_agreement(rs):
        """Official yes/no vs GAAMA fractional reward binarised at >= 0.5 (and at == 1.0)."""
        both = [r for r in rs if "reward_gaama" in r and "label_official" in r]
        if not both:
            return None
        out = {"n": len(both)}
        for name, thr in (("gaama>=0.5", 0.5), ("gaama==1", 1.0)):
            pairs = [(r["reward_gaama"] >= thr, bool(r["label_official"])) for r in both]
            agree = sum(a == b for a, b in pairs) / len(pairs)
            pa, pb = sum(a for a, _ in pairs) / len(pairs), sum(b for _, b in pairs) / len(pairs)
            pe = pa * pb + (1 - pa) * (1 - pb)
            out[name] = {"agreement": round(agree, 3),
                         "cohen_kappa": round((agree - pe) / (1 - pe), 3) if pe < 1 else None,
                         "gaama_yes_official_no": [r["question_id"] for r in both
                                                   if r["reward_gaama"] >= thr and not r["label_official"]],
                         "gaama_no_official_yes": [r["question_id"] for r in both
                                                   if r["reward_gaama"] < thr and r["label_official"]]}
        return out

    usage = {}
    for role, llm, model in (("answer", answer_llm, LLM_MODEL), ("judge_gaama", judge_llm, EVAL_MODEL),
                             ("judge_official", official_llm, args.official_judge_model)):
        u = llm.usage_snapshot()
        usage[role] = {"model": model, "calls": u["calls"], "prompt_tokens": u["prompt_tokens"],
                       "completion_tokens": u["completion_tokens"], "cost_usd_est": llm_cost(u, model)}
    # Usage accumulated over all sessions of this arm (resumed runs add up).
    cum_path = args.out_dir / "usage_cumulative.json"
    cum = json.loads(cum_path.read_text()) if cum_path.exists() else {}
    for role, u in usage.items():
        c = cum.setdefault(role, {"model": u["model"], "calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
        for k in ("calls", "prompt_tokens", "completion_tokens"):
            c[k] += u[k]
        c["cost_usd_est"] = llm_cost(c, c["model"])
    write_json_atomic(cum_path, cum)

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "config": {"ppr": args.ppr, "sim": args.sim, "belief": args.belief, "semantic_only": args.semantic_only,
                   "date_in_answer": args.date_in_answer, "budget": [PPR_BUDGET.max_facts, PPR_BUDGET.max_reflections,
                                                                     PPR_BUDGET.max_episodes],
                   "max_memory_words": MAX_MEMORY_WORDS, "depth": PPR_EXPANSION_DEPTH,
                   "llm_provider": LLM_PROVIDER, "embedding_provider": EMBEDDING_PROVIDER,
                   "answer_model": LLM_MODEL, "judge_gaama_model": EVAL_MODEL,
                   "judge_official_model": args.official_judge_model, "embedding_model": EMBEDDING_MODEL,
                   "store_dir": str(args.store_dir), "ids_file": str(args.ids), "judges": judges},
        "n": len(rows), "elapsed_sec_this_session": round(elapsed, 1),
        "gaama_fractional": agg("reward_gaama"),
        "official_accuracy": agg("label_official", cast=lambda b: 1.0 if b else 0.0),
        "judge_agreement": judge_agreement(rows),
        "memory_words_mean": round(statistics.fmean(r["memory_words"] for r in rows), 1) if rows else None,
        "failed_this_session": failed,
        "usage_this_session": usage,
        "usage_cumulative": cum,
        "cost_usd_est_cumulative": round(sum(c["cost_usd_est"] or 0 for c in cum.values()), 4),
    }
    write_json_atomic(args.out_dir / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("n", "gaama_fractional", "official_accuracy",
                                             "failed_this_session", "cost_usd_est_cumulative")}, indent=2))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
