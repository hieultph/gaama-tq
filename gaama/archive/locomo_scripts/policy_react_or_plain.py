"""Accuracy under the policy: each question answered EITHER by the plain answer
prompt (default) OR by the GRAFT ReAct agent's own answer (for flagged questions
the agent actually answered). Compares to plain-only baseline.

- non-flagged question            -> plain answer reward (pass-1)
- flagged & ReAct produced answer  -> ReAct answer reward (write_precision if
                                      already judged, else judge rep.answer vs gold)
- flagged & ReAct gave no answer   -> fall back to plain answer reward
"""
from __future__ import annotations
import json, re, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

_LOC = Path(__file__).resolve().parent
sys.path.insert(0, str(_LOC.parent.parent.parent)); sys.path.insert(0, str(_LOC))
from config import EVAL_MODEL, CATEGORY_NAMES  # noqa: E402
from locomo_eval import _compute_hypothesis_reward  # noqa: E402
from gaama.config.settings import LLMSettings  # noqa: E402
from gaama.adapters.openai_llm import OpenAILLMAdapter  # noqa: E402

MODEL = "gpt-4o-mini"
WORK = _LOC / "data" / "graft_react"
CONVS = ["conv-26","conv-30","conv-41","conv-42","conv-43","conv-44","conv-47","conv-48","conv-49","conv-50"]
CATS = ["cat1_factual","cat2_temporal","cat3_inference","cat4_detailed"]


class RetryingLLM:
    def __init__(self, inner, mx=40): self._i=inner; self._m=mx
    def complete(self, p, **k):
        d=1.0
        for _ in range(self._m):
            try: return self._i.complete(p, **k)
            except Exception as e:
                s=str(e)
                if "429" in s or "rate_limit" in s.lower(): time.sleep(min(d,20)); d=min(d*2,20); continue
                raise
        raise RuntimeError("retries")
    def __getattr__(self,n): return getattr(self._i,n)


LLM = RetryingLLM(OpenAILLMAdapter(LLMSettings(provider="openai", model=MODEL,
                  api_key_env="OPENAI_API_KEY", max_tokens=16000)))


def main():
    per_q = []   # {cat, plain_reward, react_reward_or_None, has_react_answer}
    to_judge = []  # (idx_in_per_q, question, gold, react_answer)
    for c in CONVS:
        rl = json.load(open(WORK / c / "run_log.json", encoding="utf-8"))
        reps = {r["question_idx"]: r for r in rl["pass2_repairs"] if "question_idx" in r}
        for p in rl["pass1"]:
            qi = p["question_idx"]
            rec = {"cat": p["question_type"], "plain": p["reward"], "react": None, "src": "plain"}
            if p["flagged"]:
                r = reps.get(qi)
                if r and r.get("answer"):
                    rec["src"] = "react"
                    if r.get("write_precision") is not None:
                        rec["react"] = r["write_precision"]
                    else:
                        to_judge.append((len(per_q), p["question"], p["answer"], r["answer"]))
            per_q.append(rec)

    print(f"judging {len(to_judge)} ReAct answers (flagged, non-written) ...", flush=True)
    def judge(t):
        i, q, gold, ans = t
        return i, _compute_hypothesis_reward(q, gold, ans, LLM, llm_model=MODEL, temperature=0)["reward"]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for f in as_completed([pool.submit(judge, t) for t in to_judge]):
            i, r = f.result(); per_q[i]["react"] = r

    # policy reward: react where available (and used), else plain
    def policy_reward(rec):
        return rec["react"] if (rec["src"] == "react" and rec["react"] is not None) else rec["plain"]
    n = len(per_q)
    plain_mean = sum(r["plain"] for r in per_q) / n
    policy_mean = sum(policy_reward(r) for r in per_q) / n
    react_qs = [r for r in per_q if r["src"] == "react" and r["react"] is not None]
    def m(xs, f): return round(sum(f(x) for x in xs)/len(xs), 4) if xs else None
    print("\n" + "=" * 70)
    print("POLICY: plain answer, OR GRAFT ReAct answer for flagged-and-solved Qs")
    print("-" * 70)
    print(f"  total questions                 : {n}")
    print(f"  answered by ReAct (flagged+ans) : {len(react_qs)}")
    print(f"  plain-only baseline mean reward : {plain_mean:.4f}")
    print(f"  POLICY mean reward              : {policy_mean:.4f}")
    print(f"  delta (policy - plain)          : {policy_mean-plain_mean:+.4f}")
    print(f"  on the {len(react_qs)} ReAct-answered Qs: plain {m(react_qs,lambda x:x['plain'])} -> ReAct {m(react_qs,lambda x:x['react'])}")
    print("  by category (policy):")
    for cat in CATS:
        xs=[r for r in per_q if r["cat"]==cat]
        print(f"    {cat:<15} {m(xs, policy_reward)}   (plain {m(xs, lambda x:x['plain'])})")
    print("=" * 70)
    (_LOC/"data"/"policy_react_or_plain.json").write_text(json.dumps(
        {"n":n,"react_answered":len(react_qs),"plain_mean":round(plain_mean,4),
         "policy_mean":round(policy_mean,4)}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
