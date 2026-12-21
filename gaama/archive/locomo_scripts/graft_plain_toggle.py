"""Fair GRAFT effect at the 78.6 (plain-answer) footing, belief ON.

The graft harness answers with the FLAGGED prompt (for triage), but the 78.6
reference used the PLAIN prompt -- so GRAFT-final-flagged vs 78.6-plain is
confounded by the prompt. This isolates GRAFT's TRUE effect with the prompt held
to PLAIN and belief ON: retrieve each Q from the unedited baseline graph and the
edited (post-GRAFT) graph via identical live gaama retrieval; questions whose
retrieved memory is unchanged contribute exactly 0; questions whose retrieval
changed are answered with the PLAIN prompt on both arms, 3x each, averaged.

with-GRAFT(plain) ~= without-GRAFT(plain) + net_effect, where without-GRAFT(plain)
is the 78.6 baseline. So this says whether GRAFT moves 78.6 up or down.
"""
from __future__ import annotations
import os
os.environ.setdefault("GAAMA_USE_NODE_BELIEF", "1")  # belief ON for both arms
import json, re, sys, time  # noqa: E402
from pathlib import Path  # noqa: E402
from concurrent.futures import ThreadPoolExecutor, as_completed  # noqa: E402

_LOC = Path(__file__).resolve().parent
sys.path.insert(0, str(_LOC.parent.parent.parent)); sys.path.insert(0, str(_LOC))
from config import (PPR_BUDGET, PPR_WEIGHT, PPR_SIM_WEIGHT, PPR_EXPANSION_DEPTH,
                    MAX_MEMORY_WORDS, CATEGORY_NAMES, DATA_PATH, SAMPLE_IDS)  # noqa: E402
from run_graft_react import (_make_sdk, _canonical_retrieve_opts, _capture_ranked_nodes,
                             DB_NAME, AGENT_ID, USER_ID)  # noqa: E402
from locomo_eval import load_dataset, _trim_memory_pack, _compute_hypothesis_reward  # noqa: E402
from gaama.services import answer_from_memory  # noqa: E402
from gaama.core import QueryFilters  # noqa: E402
from gaama.config.settings import LLMSettings  # noqa: E402
from gaama.adapters.openai_llm import OpenAILLMAdapter  # noqa: E402

MODEL = "gpt-4o-mini"
REPEATS = 3
RETR_WORKERS = 8
ANS_WORKERS = 5
BASE_DIR = _LOC / "data" / "graft_ablation_fixed" / "_base"
WORK_ROOT = _LOC / "data" / "graft_react"
REF_78_6 = 0.7860   # gaama live + plain + belief-on, no graft (from gaama_belief_e2e)


class RetryingLLM:
    def __init__(self, inner, max_retries=40): self._inner=inner; self._max=max_retries
    def complete(self, prompt, **kw):
        delay=1.0
        for _ in range(self._max):
            try: return self._inner.complete(prompt, **kw)
            except Exception as e:
                m=str(e)
                if "429" in m or "rate_limit" in m.lower():
                    mm=re.search(r"try again in ([0-9.]+)(ms|s)", m)
                    if mm:
                        w=float(mm.group(1)); w=w/1000 if mm.group(2)=="ms" else w
                        time.sleep(min(max(w,0.4),30)+0.3)
                    else: time.sleep(delay); delay=min(delay*2,30)
                    continue
                raise
        raise RuntimeError("retries exhausted")
    def __getattr__(self, n): return getattr(self._inner, n)


class _TextPack:
    def __init__(self, t): self._t=t
    def to_text(self, include_citations=False): return self._t


LLM = RetryingLLM(OpenAILLMAdapter(LLMSettings(
    provider="openai", model=MODEL, api_key_env="OPENAI_API_KEY", max_tokens=16000)))


def _retrieve_text(sdk, q, filters):
    pack = sdk.retrieve(q, filters=filters, budget=PPR_BUDGET, sources="ltm",
                        ppr_score_weight=PPR_WEIGHT, sim_score_weight=PPR_SIM_WEIGHT,
                        semantic_only=False, expansion_depth=PPR_EXPANSION_DEPTH,
                        max_memory_words=MAX_MEMORY_WORDS)
    pack = _trim_memory_pack(pack, MAX_MEMORY_WORDS, budget=PPR_BUDGET)
    return pack.to_text(include_citations=False).strip()


def _avg_plain_reward(q, gold, mem):
    rs = []
    for _ in range(REPEATS):
        ans = answer_from_memory(q, _TextPack(mem), llm=LLM, model=MODEL, temperature=0)
        rs.append(_compute_hypothesis_reward(q, gold, ans, LLM, llm_model=MODEL, temperature=0)["reward"])
    return round(sum(rs)/len(rs), 4)


def main():
    base_sdk = _make_sdk(BASE_DIR)
    all_changed, n_total, n_changed = [], 0, 0
    t0 = time.time()
    for conv in SAMPLE_IDS:
        edited_dir = WORK_ROOT / conv
        if not (edited_dir / DB_NAME).exists():
            print(f"[{conv}] SKIP (no edited DB)", flush=True); continue
        ed_sdk = _make_sdk(edited_dir)
        filters = QueryFilters(agent_id=AGENT_ID, user_id=USER_ID, task_id=conv)
        dataset = load_dataset(DATA_PATH)
        sample = next((it for it in dataset if it.get("sample_id") == conv), None)
        questions = [q for q in sample.get("qa", [])
                     if q.get("category") in CATEGORY_NAMES and q.get("answer")]
        n_total += len(questions)

        def _scan(qa):
            q = qa["question"]
            mb = _retrieve_text(base_sdk, q, filters)
            mg = _retrieve_text(ed_sdk, q, filters)
            if mb == mg: return None
            ranked = _capture_ranked_nodes(ed_sdk._orchestrator._ltm_retriever, q,
                                           _canonical_retrieve_opts(filters, PPR_WEIGHT))
            return {"conv": conv, "q": q, "gold": str(qa["answer"]),
                    "cat": CATEGORY_NAMES[qa["category"]], "mb": mb, "mg": mg,
                    "graftr": any(str(r["node_id"]).startswith("fact-graftr-") for r in ranked)}
        changed = []
        with ThreadPoolExecutor(max_workers=RETR_WORKERS) as pool:
            for f in as_completed([pool.submit(_scan, qa) for qa in questions]):
                r = f.result()
                if r: changed.append(r)
        n_changed += len(changed)
        print(f"[{conv}] {len(questions)}Q -> {len(changed)} changed retrieval ({time.time()-t0:.0f}s)", flush=True)

        def _score(c):
            rb = _avg_plain_reward(c["q"], c["gold"], c["mb"])
            rg = _avg_plain_reward(c["q"], c["gold"], c["mg"])
            return {k: c[k] for k in ("conv","q","gold","cat","graftr")} | {"r_base": rb, "r_graft": rg, "delta": round(rg-rb,4)}
        with ThreadPoolExecutor(max_workers=ANS_WORKERS) as pool:
            for f in as_completed([pool.submit(_score, c) for c in changed]):
                all_changed.append(f.result())

    imp = [c for c in all_changed if c["delta"] > 1e-9]
    reg = [c for c in all_changed if c["delta"] < -1e-9]
    sm = [c for c in all_changed if abs(c["delta"]) <= 1e-9]
    sum_delta = sum(c["delta"] for c in all_changed)
    net_pp = round(100*sum_delta/n_total, 4) if n_total else 0.0
    def mean(xs): return round(sum(xs)/len(xs),4) if xs else None
    summary = {"model": MODEL, "answer_prompt": "plain", "belief": "on", "repeats": REPEATS,
               "n_total": n_total, "n_changed_retrieval": n_changed, "n_scored": len(all_changed),
               "changed_without_graft": mean([c["r_base"] for c in all_changed]),
               "changed_with_graft": mean([c["r_graft"] for c in all_changed]),
               "improved": len(imp), "regressed": len(reg), "unchanged": len(sm),
               "net_effect_pp": net_pp,
               "ref_without_graft_full": REF_78_6,
               "est_with_graft_full": round(REF_78_6 + sum_delta/n_total, 4) if n_total else None}
    (_LOC/"data"/"graft_plain_toggle.json").write_text(
        json.dumps({"summary": summary, "changed": sorted(all_changed, key=lambda c:c["delta"])}, indent=2),
        encoding="utf-8")
    print("\n" + "="*74)
    print("GRAFT effect at PLAIN-answer footing (belief ON) -- fair vs 78.6")
    print("-"*74)
    print(f"  total {n_total} | retrieval changed by GRAFT: {n_changed}")
    print(f"  on changed subset: without-GRAFT {summary['changed_without_graft']} -> with-GRAFT {summary['changed_with_graft']}")
    print(f"  improved {len(imp)} | regressed {len(reg)} | unchanged {len(sm)}")
    print(f"  NET GRAFT effect on full {n_total}-Q set: {net_pp:+} pp")
    print(f"  => no-GRAFT plain (78.6 ref) {REF_78_6}  ->  with-GRAFT plain ~= {summary['est_with_graft_full']}")
    print("="*74)


if __name__ == "__main__":
    main()
