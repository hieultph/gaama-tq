"""Isolate the answer-prompt effect on the 79.1% vs 77.5% baseline gap  (v2).

v2 fixes over isolate_prompt_effect.py (whose run cratered to plain=0.476 and
logged only rewards, so it could not be diagnosed):

  * LOGS the generated answers (plain + flagged) next to the paper's stored one.
  * Adds a 4th measurement -- RE-JUDGE the paper's OWN stored hypothesis with our
    judge. This decomposes the gap:
        judge_drift        = rejudge_paper - paper_stored   (should be ~0)
        answer_repro_gap   = plain        - rejudge_paper   (should be ~0; plain
                             uses the SAME prompt the paper used)
        prompt_effect      = flagged      - plain           (the thing we want)
    If rejudge_paper << paper_stored the JUDGE is the confound, NOT the prompt.
  * Builds a FRESH gpt-4o-mini adapter exactly like production (not the extractor
    handle the v1 script reached into).
  * Per-question self-check + a divergence report that prints answers whenever
    plain disagrees with the paper by >= 0.5, so a broken harness is obvious.

Retrieval and judge are held FIXED (we reuse the paper's stored retrieved_memory);
only the answer prompt varies:
  * plain   = answer_from_memory           (what the paper used)
  * flagged = answer_from_memory_flagged   (what the graft_react baseline uses)

Usage:
  python isolate_prompt_effect_v2.py --mode sanity   # ~8/category, prints diag
  python isolate_prompt_effect_v2.py --mode full     # all 1540
"""
from __future__ import annotations
import argparse, json, re, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

_LOC = Path(__file__).resolve().parent
sys.path.insert(0, str(_LOC.parent.parent.parent)); sys.path.insert(0, str(_LOC))

from config import CATEGORY_NAMES  # noqa: E402
from gaama.config.settings import LLMSettings  # noqa: E402
from gaama.adapters.openai_llm import OpenAILLMAdapter  # noqa: E402
from gaama.infra.prompt_loader import load_prompt  # noqa: E402
from locomo_eval import _compute_hypothesis_reward  # noqa: E402

MODEL = "gpt-4o-mini"           # ALWAYS gpt-4o-mini, per request
PROGRESS = _LOC.parent.parent.parent / "evals" / "locomo_sdk" / "data" / "retrieve_evaluate_progress.json"
CATS = ["cat1_factual", "cat2_temporal", "cat3_inference", "cat4_detailed"]
WORKERS = 5                     # low-TPM org (200k/min): modest concurrency + retry on 429
DIVERGE = 0.5                   # |plain - paper| >= this -> print the answers


class RetryingLLM:
    """Wrap an adapter so EVERY .complete() retries on 429 until it succeeds, so
    rate-limiting can never silently score a call as a failure (0 reward)."""
    def __init__(self, inner, max_retries: int = 40):
        self._inner = inner; self._max = max_retries

    def complete(self, prompt, **kw):
        delay = 1.0
        for _ in range(self._max):
            try:
                return self._inner.complete(prompt, **kw)
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                if "429" in msg or "rate_limit" in msg.lower():
                    m = re.search(r"try again in ([0-9.]+)(ms|s)", msg)
                    if m:
                        w = float(m.group(1)); w = w / 1000 if m.group(2) == "ms" else w
                        time.sleep(min(max(w, 0.4), 30) + 0.3)
                    else:
                        time.sleep(delay); delay = min(delay * 2, 30)
                    continue
                raise
        raise RuntimeError("rate-limit retries exhausted")

    def __getattr__(self, n):
        return getattr(self._inner, n)


LLM = RetryingLLM(OpenAILLMAdapter(LLMSettings(
    provider="openai", model=MODEL, api_key_env="OPENAI_API_KEY", max_tokens=16000)))


def _plain_answer(q, mem):
    p = load_prompt("answer_from_memory", {"query": q, "memory_text": mem})
    return (LLM.complete(p, max_tokens=512, model=MODEL, temperature=0) or "").strip()


def _flagged_answer(q, mem):
    p = load_prompt("answer_from_memory_flagged", {"query": q, "memory_text": mem})
    raw = (LLM.complete(p, max_tokens=512, model=MODEL, temperature=0) or "").strip()
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            a = str(json.loads(m.group(0)).get("answer", "")).strip()
            if a:
                return a
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
    return raw   # parse fail -> use raw text (mirrors answer_with_sufficiency)


def _reward(q, gold, hyp):
    return _compute_hypothesis_reward(q, gold, hyp, LLM, llm_model=MODEL, temperature=0)["reward"]


def _one(x):
    q = x["question"]; gold = str(x.get("answer", "")); mem = x.get("retrieved_memory", "")
    if not mem or not mem.strip():
        return None
    paper_hyp = str(x.get("hypothesis", ""))
    plain_ans = _plain_answer(q, mem)
    flagged_ans = _flagged_answer(q, mem)
    return {
        "cat": x.get("question_type", "?"),
        "question": q,
        "gold": gold,
        "paper": round(float(x.get("reward", 0.0)), 4),          # stored (read only)
        "rejudge_paper": _reward(q, gold, paper_hyp),            # paper's OWN answer, our judge
        "plain": _reward(q, gold, plain_ans),                    # plain prompt, our judge
        "flagged": _reward(q, gold, flagged_ans),                # flagged prompt, our judge
        "paper_hyp": paper_hyp,
        "plain_ans": plain_ans,
        "flagged_ans": flagged_ans,
    }


def _sample(rows, per_cat):
    """Deterministic stratified sample: first `per_cat` usable rows of each category."""
    out, seen = [], {c: 0 for c in CATS}
    for x in rows:
        c = x.get("question_type", "?")
        mem = x.get("retrieved_memory", "")
        if c in seen and seen[c] < per_cat and mem and mem.strip():
            out.append(x); seen[c] += 1
        if all(seen[c] >= per_cat for c in CATS):
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sanity", "full"], default="sanity")
    ap.add_argument("--per-cat", type=int, default=8, help="sanity: rows per category")
    args = ap.parse_args()

    data = json.loads(PROGRESS.read_text(encoding="utf-8", errors="replace"))
    rows = data if isinstance(data, list) else (data.get("results") or [])
    work = rows if args.mode == "full" else _sample(rows, args.per_cat)
    print(f"[{args.mode}] model={MODEL}  re-answering {len(work)} questions "
          f"(plain vs flagged) on the paper's OWN stored memory ...", flush=True)

    out, t0 = [], time.time()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futs = [pool.submit(_one, x) for x in work]
        for i, f in enumerate(as_completed(futs), 1):
            try:
                r = f.result()
                if r:
                    out.append(r)
            except Exception as e:  # noqa: BLE001
                print("  err:", str(e)[:160], flush=True)
            if i % 25 == 0:
                print(f"  {i}/{len(work)} done, {len(out)} usable ({time.time()-t0:.0f}s)", flush=True)

    def mean(xs): return round(sum(xs) / len(xs), 4) if xs else None
    keys = ["paper", "rejudge_paper", "plain", "flagged"]
    summary = {"n": len(out), "model": MODEL,
               **{k: mean([r[k] for r in out]) for k in keys},
               "by_cat": {c: {k: mean([r[k] for r in out if r["cat"] == c]) for k in keys}
                          for c in CATS}}
    summary["judge_drift"] = (round(summary["rejudge_paper"] - summary["paper"], 4)
                              if summary["rejudge_paper"] is not None else None)
    summary["answer_repro_gap"] = (round(summary["plain"] - summary["rejudge_paper"], 4)
                                   if summary["plain"] is not None else None)
    summary["prompt_effect"] = (round(summary["flagged"] - summary["plain"], 4)
                                if summary["flagged"] is not None else None)

    # rows where plain disagrees with the paper's stored reward the most
    diverge = sorted([r for r in out if abs(r["plain"] - r["paper"]) >= DIVERGE],
                     key=lambda r: abs(r["plain"] - r["paper"]), reverse=True)

    tag = args.mode
    (_LOC / "data" / f"prompt_isolation_v2_{tag}.json").write_text(
        json.dumps({"summary": summary, "n_diverge": len(diverge), "rows": out}, indent=2),
        encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"PROMPT-EFFECT ISOLATION v2  [{tag}]  (identical memory = paper's stored retrieval)")
    print("-" * 78)
    print(f"  n = {summary['n']}   model = {MODEL}")
    print(f"  paper stored reward        : {summary['paper']}   (target ~0.79)")
    print(f"  RE-JUDGE paper's own answer: {summary['rejudge_paper']}   <- judge faithfulness")
    print(f"  PLAIN  prompt (reproduced) : {summary['plain']}")
    print(f"  FLAGGED prompt             : {summary['flagged']}")
    print("  " + "-" * 40)
    print(f"  judge_drift      (rejudge - paper) = {summary['judge_drift']:+}   (want ~0)")
    print(f"  answer_repro_gap (plain - rejudge) = {summary['answer_repro_gap']:+}   (want ~0)")
    print(f"  prompt_effect    (flagged - plain) = {summary['prompt_effect']:+}   <- ANSWER")
    print("  by category (paper / rejudge / plain / flagged):")
    for c in CATS:
        b = summary["by_cat"][c]
        print(f"    {c:<15} {b['paper']} / {b['rejudge_paper']} / {b['plain']} / {b['flagged']}")
    print("-" * 78)
    print(f"  divergences (|plain - paper| >= {DIVERGE}): {len(diverge)}/{len(out)}")
    for r in diverge[:6]:
        print(f"\n  [{r['cat']}] paper={r['paper']} rejudge={r['rejudge_paper']} "
              f"plain={r['plain']} flagged={r['flagged']}")
        print(f"    Q    : {r['question'][:140]}")
        print(f"    GOLD : {r['gold'][:140]}")
        print(f"    PAPER: {r['paper_hyp'][:160]}")
        print(f"    PLAIN: {r['plain_ans'][:160]}")
    print("=" * 78)
    print("INTERPRETATION:")
    print("  judge_drift big-negative -> the JUDGE differs from the paper's; the gap is NOT the prompt.")
    print("  judge_drift ~0 AND answer_repro_gap ~0 -> harness faithful; trust prompt_effect.")
    print("  prompt_effect strongly negative -> the flagged prompt is what costs the ~1.5pp.")


if __name__ == "__main__":
    main()
