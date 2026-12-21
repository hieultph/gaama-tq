"""Full end-to-end LoCoMo eval on the baseline DB with gaama's retriever now
using node BELIEF (like the SDK), vs the legacy belief-agnostic gaama.

Pipeline per question (real search + retrieval + answer, live on the frozen
pre-GRAFT concept graph):
    gaama.retrieve (PPR, ppr=0.1, budget, trim 1000w) -> answer_from_memory
    (PLAIN prompt, gpt-4o-mini, temp0) -> fractional-coverage judge vs gold.

Belief toggle via env GAAMA_USE_NODE_BELIEF (read at call time in _belief_weight):
    ON  -> score = belief * (w_ppr*ppr + w_sim*sim)   (SDK-equivalent, the change)
    OFF -> score = (w_ppr*ppr + w_sim*sim)             (legacy gaama)

Retrieval is deterministic per mode, so questions whose ON/OFF retrieved memory
is identical get the SAME answer reward (reuse it, no extra call, no noise);
only questions whose retrieval changed are answered twice. Env is flipped only
between phases (never during threaded work) to avoid races.
"""
from __future__ import annotations
import os, json, re, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

_LOC = Path(__file__).resolve().parent
sys.path.insert(0, str(_LOC.parent.parent.parent)); sys.path.insert(0, str(_LOC))
from config import (PPR_BUDGET, PPR_WEIGHT, PPR_SIM_WEIGHT, PPR_EXPANSION_DEPTH,
                    MAX_MEMORY_WORDS, CATEGORY_NAMES, DATA_PATH, SAMPLE_IDS)  # noqa: E402
from run_graft_react import _make_sdk, DB_NAME, AGENT_ID, USER_ID  # noqa: E402
from locomo_eval import load_dataset, _trim_memory_pack, _compute_hypothesis_reward  # noqa: E402
from gaama.services import answer_from_memory  # noqa: E402
from gaama.core import QueryFilters  # noqa: E402
from gaama.config.settings import LLMSettings  # noqa: E402
from gaama.adapters.openai_llm import OpenAILLMAdapter  # noqa: E402

MODEL = "gpt-4o-mini"
BASE_DIR = _LOC / "data" / "graft_ablation_fixed" / "_base"
CATS = ["cat1_factual", "cat2_temporal", "cat3_inference", "cat4_detailed"]
RETR_WORKERS = 8
ANS_WORKERS = 5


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
        raise RuntimeError("rate-limit retries exhausted")
    def __getattr__(self, n): return getattr(self._inner, n)


class _TextPack:
    def __init__(self, t): self._t=t
    def to_text(self, include_citations=False): return self._t


LLM = RetryingLLM(OpenAILLMAdapter(LLMSettings(
    provider="openai", model=MODEL, api_key_env="OPENAI_API_KEY", max_tokens=16000)))
SDK = _make_sdk(BASE_DIR)


def _retrieve(q, filters):
    pack = SDK.retrieve(q, filters=filters, budget=PPR_BUDGET, sources="ltm",
                        ppr_score_weight=PPR_WEIGHT, sim_score_weight=PPR_SIM_WEIGHT,
                        semantic_only=False, expansion_depth=PPR_EXPANSION_DEPTH,
                        max_memory_words=MAX_MEMORY_WORDS)
    pack = _trim_memory_pack(pack, MAX_MEMORY_WORDS, budget=PPR_BUDGET)
    return pack.to_text(include_citations=False).strip()


def _answer_reward(q, gold, mem):
    if not mem:
        return 0.0
    ans = answer_from_memory(q, _TextPack(mem), llm=LLM, model=MODEL, temperature=0)
    return _compute_hypothesis_reward(q, gold, ans, LLM, llm_model=MODEL, temperature=0)["reward"]


def _retrieve_all(items, label):
    out = {}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=RETR_WORKERS) as pool:
        futs = {pool.submit(_retrieve, it["q"], it["filters"]): i for i, it in enumerate(items)}
        done = 0
        for f in as_completed(futs):
            out[futs[f]] = f.result(); done += 1
            if done % 200 == 0:
                print(f"  [{label}] retrieved {done}/{len(items)} ({time.time()-t0:.0f}s)", flush=True)
    return out


def main():
    items = []
    for conv in SAMPLE_IDS:
        dataset = load_dataset(DATA_PATH)
        sample = next((it for it in dataset if it.get("sample_id") == conv), None)
        filt = QueryFilters(agent_id=AGENT_ID, user_id=USER_ID, task_id=conv)
        for qa in sample.get("qa", []):
            if qa.get("category") in CATEGORY_NAMES and qa.get("answer"):
                items.append({"conv": conv, "q": qa["question"], "gold": str(qa["answer"]),
                              "cat": CATEGORY_NAMES[qa["category"]], "filters": filt})
    print(f"{len(items)} questions; model={MODEL}; PLAIN answer; live retrieval on baseline DB", flush=True)

    # Phase 1: retrieval with belief ON (the change) and OFF (control) -- deterministic
    os.environ["GAAMA_USE_NODE_BELIEF"] = "1"
    mem_on = _retrieve_all(items, "belief=ON")
    os.environ["GAAMA_USE_NODE_BELIEF"] = "0"
    mem_off = _retrieve_all(items, "belief=OFF")
    n_changed = sum(1 for i in range(len(items)) if mem_on[i] != mem_off[i])
    print(f"retrieval differs (ON vs OFF) on {n_changed}/{len(items)} questions", flush=True)

    # Phase 2: answer+judge mem_on for all; mem_off only where retrieval changed (else reuse)
    def score_on(i):
        it = items[i]; return i, _answer_reward(it["q"], it["gold"], mem_on[i])
    r_on = {}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=ANS_WORKERS) as pool:
        for f in as_completed([pool.submit(score_on, i) for i in range(len(items))]):
            i, r = f.result(); r_on[i] = r
            if len(r_on) % 200 == 0:
                print(f"  [answer ON] {len(r_on)}/{len(items)} ({time.time()-t0:.0f}s)", flush=True)

    changed = [i for i in range(len(items)) if mem_on[i] != mem_off[i]]
    def score_off(i):
        it = items[i]; return i, _answer_reward(it["q"], it["gold"], mem_off[i])
    r_off = dict(r_on)  # reuse for unchanged
    with ThreadPoolExecutor(max_workers=ANS_WORKERS) as pool:
        for f in as_completed([pool.submit(score_off, i) for i in changed]):
            i, r = f.result(); r_off[i] = r

    def agg(rd, pred=lambda it: True):
        xs = [rd[i] for i in range(len(items)) if pred(items[i])]
        return round(sum(xs) / len(xs), 4) if xs else None
    summary = {
        "n": len(items), "model": MODEL, "answer_prompt": "plain",
        "n_retrieval_changed": n_changed,
        "with_belief_overall": agg(r_on),
        "without_belief_overall": agg(r_off),
        "delta_pp": round(100 * (agg(r_on) - agg(r_off)), 3),
        "with_belief_by_cat": {c: agg(r_on, lambda it, c=c: it["cat"] == c) for c in CATS},
        "without_belief_by_cat": {c: agg(r_off, lambda it, c=c: it["cat"] == c) for c in CATS},
    }
    (_LOC / "data" / "gaama_belief_e2e.json").write_text(
        json.dumps({"summary": summary,
                    "rows": [{"conv": items[i]["conv"], "cat": items[i]["cat"],
                              "q": items[i]["q"], "r_on": r_on[i], "r_off": r_off[i],
                              "changed": mem_on[i] != mem_off[i]} for i in range(len(items))]},
                   indent=2), encoding="utf-8")

    print("\n" + "=" * 74)
    print("GAAMA END-TO-END on baseline DB (live retrieve + PLAIN answer + judge)")
    print("-" * 74)
    print(f"  n={summary['n']}  model={MODEL}  retrieval changed by belief: {n_changed}")
    print(f"  WITHOUT belief (legacy gaama) : {summary['without_belief_overall']}")
    print(f"  WITH belief    (SDK-like, NEW): {summary['with_belief_overall']}")
    print(f"  --> belief effect = {summary['delta_pp']:+} pp")
    print(f"  reference: stored SDK retrieval replay ~0.783 (plain) / paper 0.791")
    print("  by category (without / with):")
    for c in CATS:
        print(f"    {c:<15} {summary['without_belief_by_cat'][c]} / {summary['with_belief_by_cat'][c]}")
    print("=" * 74)


if __name__ == "__main__":
    main()
