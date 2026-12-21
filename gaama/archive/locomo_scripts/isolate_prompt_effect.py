"""Isolate the answer-prompt effect on the 79.1% vs 77.5% baseline gap.

Method: take the PAPER run's OWN stored retrieved_memory for every question
(evals/locomo_sdk/data/retrieve_evaluate_progress.json) and re-answer it with
BOTH prompts, then judge with the same evaluator. Retrieval and judge are held
FIXED; only the prompt varies.

  * plain   = load_prompt("answer_from_memory")           (what the paper used)
  * flagged = load_prompt("answer_from_memory_flagged")   (what my runs use)

If flagged << plain on identical memory, the gap IS the prompt. If flagged ~=
plain ~= paper, the gap is NOT the prompt (it is retrieval-param differences).
"""
from __future__ import annotations
import json, re, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

_LOC = Path(__file__).resolve().parent
sys.path.insert(0, str(_LOC.parent.parent.parent)); sys.path.insert(0, str(_LOC))
import run_graft_react as ra
from config import EVAL_MODEL, CATEGORY_NAMES
from gaama.infra.prompt_loader import load_prompt
from locomo_eval import _compute_hypothesis_reward

PROGRESS = _LOC.parent.parent.parent / "evals" / "locomo_sdk" / "data" / "retrieve_evaluate_progress.json"
CATS = ["cat1_factual", "cat2_temporal", "cat3_inference", "cat4_detailed"]
WORKERS = 4   # low-TPM org (200k/min): keep concurrency modest + retry on 429


class RetryingLLM:
    """Wrap an LLM adapter so EVERY .complete() retries on 429 until it succeeds.

    Guarantees no call is silently dropped or scored as a failure -- essential so
    rate-limiting can't corrupt the rewards (a throttled judge must not return 0).
    """
    def __init__(self, inner, max_retries: int = 40):
        self._inner = inner; self._max = max_retries
    def complete(self, prompt, **kw):
        delay = 1.0
        for _ in range(self._max):
            try:
                return self._inner.complete(prompt, **kw)
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                if "429" in msg or "rate_limit" in msg or "Rate limit" in msg:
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


# LLM adapter from a throwaway empty-DB SDK (no retrieval done here).
_scratch = _LOC / "data" / "_prompt_iso_scratch"
_scratch.mkdir(parents=True, exist_ok=True)
sdk = ra._make_sdk(_scratch)
LLM = RetryingLLM(sdk._orchestrator._extractor._llm)


def _plain(q, mem):
    p = load_prompt("answer_from_memory", {"query": q, "memory_text": mem})
    return (LLM.complete(p, max_tokens=512, model=EVAL_MODEL, temperature=0) or "").strip()


def _flagged(q, mem):
    p = load_prompt("answer_from_memory_flagged", {"query": q, "memory_text": mem})
    raw = (LLM.complete(p, max_tokens=512, model=EVAL_MODEL, temperature=0) or "").strip()
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            d = json.loads(m.group(0)); a = str(d.get("answer", "")).strip()
            if a:
                return a
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
    return raw


def _reward(q, gold, hyp):
    return _compute_hypothesis_reward(q, gold, hyp, LLM, llm_model=EVAL_MODEL,
                                      temperature=0)["reward"]


def _one(x):
    q = x["question"]; gold = str(x.get("answer", "")); mem = x.get("retrieved_memory", "")
    if not mem or not mem.strip():
        return None
    pa = _plain(q, mem); fa = _flagged(q, mem)
    return {"cat": x.get("question_type", "?"), "paper": x.get("reward", 0.0),
            "plain": _reward(q, gold, pa), "flagged": _reward(q, gold, fa)}


def main():
    data = json.loads(PROGRESS.read_text(encoding="utf-8", errors="replace"))
    rows = data if isinstance(data, list) else (data.get("results") or [])
    print(f"loaded {len(rows)} paper results; re-answering with plain vs flagged "
          f"on IDENTICAL memory ...", flush=True)
    out = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futs = [pool.submit(_one, x) for x in rows]
        for i, f in enumerate(as_completed(futs), 1):
            try:
                r = f.result()
                if r:
                    out.append(r)
            except Exception as e:
                print("  err:", str(e)[:120], flush=True)
            if i % 100 == 0:
                print(f"  {i}/{len(rows)} done, {len(out)} usable ({time.time()-t0:.0f}s)", flush=True)

    def mean(xs): return round(sum(xs) / len(xs), 4) if xs else None
    res = {"n": len(out),
           "paper_stored": mean([r["paper"] for r in out]),
           "plain_reproduced": mean([r["plain"] for r in out]),
           "flagged": mean([r["flagged"] for r in out])}
    res["by_cat"] = {c: {"paper": mean([r["paper"] for r in out if r["cat"] == c]),
                         "plain": mean([r["plain"] for r in out if r["cat"] == c]),
                         "flagged": mean([r["flagged"] for r in out if r["cat"] == c])}
                     for c in CATS}
    (_LOC / "data" / "prompt_isolation_result.json").write_text(
        json.dumps({"summary": res, "rows": out}, indent=2), encoding="utf-8")

    print("\n" + "=" * 70)
    print("PROMPT-EFFECT ISOLATION (identical memory = paper's stored retrieval)")
    print("-" * 70)
    print(f"  n = {res['n']}")
    print(f"  paper stored reward       : {res['paper_stored']}   (target ~0.7913)")
    print(f"  PLAIN  prompt (reproduced): {res['plain_reproduced']}")
    print(f"  FLAGGED prompt            : {res['flagged']}")
    print(f"  --> prompt effect (flagged - plain) = "
          f"{round(res['flagged'] - res['plain_reproduced'], 4):+}")
    print("  by category (paper / plain / flagged):")
    for c in CATS:
        b = res["by_cat"][c]
        print(f"    {c:<15} {b['paper']} / {b['plain']} / {b['flagged']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
