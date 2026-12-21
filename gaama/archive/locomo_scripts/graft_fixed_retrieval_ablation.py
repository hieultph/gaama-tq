"""Noise-controlled GRAFT toggle: hold retrieval-source + prompt + model FIXED,
vary ONLY the GRAFT edits.

Why: comparing the GRAFT run's 77.67 to the isolate's ~78.3 is invalid -- those
use DIFFERENT retrieval sources (live re-retrieval vs the paper's stored memory).
The clean question is: with the SAME live-retrieval pipeline, do GRAFT's edits
raise or lower accuracy?

Method (per question):
  * retrieve from the UNEDITED baseline graph  -> mem_base   (live, ppr=0.1, trim 1000w)
  * retrieve from the EDITED (post-GRAFT) graph -> mem_graft  (same params)
  Retrieval is deterministic given a DB, so if mem_base == mem_graft, GRAFT changed
  nothing for that question -> delta is EXACTLY 0, no answering needed (no noise).
  Only for questions whose retrieved memory actually CHANGED do we answer BOTH arms
  (flagged prompt, gpt-4o-mini, temp0), REPEATS times each, and average the reward
  to damp temp-0 answer/judge noise. The difference is then 100% attributable to
  GRAFT's edits.

Base graph = the frozen pre-GRAFT concept graph (one shared copy, filtered per conv).
Edited graphs = the per-conv DBs written by run_graft_react.py --sample all.
"""
from __future__ import annotations
import json, sqlite3, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

_LOC = Path(__file__).resolve().parent
sys.path.insert(0, str(_LOC.parent.parent.parent)); sys.path.insert(0, str(_LOC))

from config import (  # noqa: E402
    PPR_BUDGET, PPR_WEIGHT, PPR_SIM_WEIGHT, PPR_EXPANSION_DEPTH,
    MAX_MEMORY_WORDS, EVAL_MODEL, CATEGORY_NAMES, DATA_PATH, SAMPLE_IDS,
)
import run_graft_react as ra  # noqa: E402
from run_graft_react import (  # noqa: E402
    _make_sdk, _canonical_retrieve_opts, _capture_ranked_nodes,
    DEFAULT_SOURCE_DB, WORK_ROOT, DB_NAME, AGENT_ID, USER_ID,
)
from locomo_eval import load_dataset, _trim_memory_pack, _compute_hypothesis_reward  # noqa: E402
from gaama.services import answer_with_sufficiency  # noqa: E402
from gaama.core import QueryFilters  # noqa: E402

MODEL = "gpt-4o-mini"
REPEATS = 3          # answer+judge each arm this many times on CHANGED questions, average
RETR_WORKERS = 8
ANS_WORKERS = 5
BASE_DIR = _LOC / "data" / "graft_ablation_fixed" / "_base"


def _retrieve_text(sdk, question, filters):
    """Live retrieve -> trim -> to_text, exactly mirroring run_graft_react pass-1."""
    pack = sdk.retrieve(
        question, filters=filters, budget=PPR_BUDGET, sources="ltm",
        ppr_score_weight=PPR_WEIGHT, sim_score_weight=PPR_SIM_WEIGHT,
        semantic_only=False, expansion_depth=PPR_EXPANSION_DEPTH,
        max_memory_words=MAX_MEMORY_WORDS,
    )
    pack = _trim_memory_pack(pack, MAX_MEMORY_WORDS, budget=PPR_BUDGET)
    return pack.to_text(include_citations=False).strip()


def _avg_reward(sdk_llm, question, gold, mem):
    """Answer (flagged prompt) + judge REPEATS times on fixed memory; return mean reward."""
    rs = []
    for _ in range(REPEATS):
        ans, _suf = answer_with_sufficiency(question, _TextPack(mem), llm=sdk_llm,
                                            model=MODEL, temperature=0)
        r = _compute_hypothesis_reward(question, gold, ans, sdk_llm,
                                       llm_model=MODEL, temperature=0)["reward"]
        rs.append(r)
    return round(sum(rs) / len(rs), 4), rs


class _TextPack:
    """Minimal MemoryPack stand-in: answer_with_sufficiency only calls .to_text()."""
    def __init__(self, text): self._t = text
    def to_text(self, include_citations=False): return self._t


def _copy_base():
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    (BASE_DIR / "blobs").mkdir(exist_ok=True)
    dst_db = BASE_DIR / DB_NAME
    if dst_db.exists() and dst_db.stat().st_size == DEFAULT_SOURCE_DB.stat().st_size:
        print(f"base DB already present ({dst_db})", flush=True); return
    print(f"copying frozen base DB -> {dst_db} ...", flush=True)
    src = sqlite3.connect(str(DEFAULT_SOURCE_DB)); dst = sqlite3.connect(str(dst_db))
    src.backup(dst); src.close(); dst.close()


def main():
    samples = SAMPLE_IDS
    _copy_base()
    base_sdk = _make_sdk(BASE_DIR)
    base_llm = base_sdk._orchestrator._extractor._llm

    all_changed = []     # per changed question: dict
    n_total = 0
    n_changed = 0
    t0 = time.time()

    for conv in samples:
        edited_dir = WORK_ROOT / conv
        if not (edited_dir / DB_NAME).exists():
            print(f"[{conv}] SKIP -- no edited DB (run run_graft_react first)", flush=True); continue
        ed_sdk = _make_sdk(edited_dir)
        ed_llm = ed_sdk._orchestrator._extractor._llm
        filters = QueryFilters(agent_id=AGENT_ID, user_id=USER_ID, task_id=conv)

        dataset = load_dataset(DATA_PATH)
        sample = next((it for it in dataset if it.get("sample_id") == conv), None)
        questions = [q for q in sample.get("qa", [])
                     if q.get("category") in CATEGORY_NAMES and q.get("answer")]
        n_total += len(questions)

        # ---- Phase 1: retrieval diff (deterministic; embeddings only) ----
        def _scan(qa):
            q = qa["question"]
            mb = _retrieve_text(base_sdk, q, filters)
            mg = _retrieve_text(ed_sdk, q, filters)
            if mb == mg:
                return None
            ranked = _capture_ranked_nodes(ed_sdk._orchestrator._ltm_retriever, q,
                                           _canonical_retrieve_opts(filters, PPR_WEIGHT))
            has_graftr = any(str(r["node_id"]).startswith("fact-graftr-") for r in ranked)
            return {"conv": conv, "question": q, "gold": str(qa.get("answer", "")),
                    "cat": CATEGORY_NAMES.get(qa.get("category", 0), "?"),
                    "mem_base": mb, "mem_graft": mg, "graftr_in_topk": has_graftr}

        changed = []
        with ThreadPoolExecutor(max_workers=RETR_WORKERS) as pool:
            for f in as_completed([pool.submit(_scan, qa) for qa in questions]):
                r = f.result()
                if r:
                    changed.append(r)
        n_changed += len(changed)
        print(f"[{conv}] {len(questions)} Q -> {len(changed)} with CHANGED retrieval "
              f"({sum(c['graftr_in_topk'] for c in changed)} have a graftr node in top-k) "
              f"[{time.time()-t0:.0f}s]", flush=True)

        # ---- Phase 2: answer BOTH arms only on changed questions ----
        def _score(c):
            rb, rbs = _avg_reward(base_llm, c["question"], c["gold"], c["mem_base"])
            rg, rgs = _avg_reward(ed_llm, c["question"], c["gold"], c["mem_graft"])
            return {**{k: c[k] for k in ("conv", "question", "gold", "cat", "graftr_in_topk")},
                    "r_base": rb, "r_graft": rg, "delta": round(rg - rb, 4),
                    "r_base_runs": rbs, "r_graft_runs": rgs}
        with ThreadPoolExecutor(max_workers=ANS_WORKERS) as pool:
            for f in as_completed([pool.submit(_score, c) for c in changed]):
                all_changed.append(f.result())

    # ---- Report ----
    def mean(xs): return round(sum(xs) / len(xs), 4) if xs else None
    imp = [c for c in all_changed if c["delta"] > 1e-9]
    reg = [c for c in all_changed if c["delta"] < -1e-9]
    sm = [c for c in all_changed if abs(c["delta"]) <= 1e-9]
    sum_delta = sum(c["delta"] for c in all_changed)
    summary = {
        "model": MODEL, "repeats": REPEATS, "n_total": n_total,
        "n_changed_retrieval": n_changed, "n_scored": len(all_changed),
        "changed_subset": {
            "without_graft_mean": mean([c["r_base"] for c in all_changed]),
            "with_graft_mean": mean([c["r_graft"] for c in all_changed]),
            "improved": len(imp), "regressed": len(reg), "unchanged": len(sm),
        },
        "full_set_effect_pp": round(100 * sum_delta / n_total, 4) if n_total else None,
        "sum_delta_reward": round(sum_delta, 4),
    }
    out = {"summary": summary, "changed": sorted(all_changed, key=lambda c: c["delta"])}
    (_LOC / "data" / "graft_fixed_retrieval_ablation.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print("GRAFT FIXED-RETRIEVAL TOGGLE  (same live retrieval + prompt; only edits vary)")
    print("-" * 78)
    print(f"  total questions            : {n_total}")
    print(f"  retrieval CHANGED by GRAFT : {n_changed}  (the only Qs GRAFT can affect;")
    print(f"                               all others identical -> contribute exactly 0)")
    print(f"  of those, graftr node in top-k: {sum(c['graftr_in_topk'] for c in all_changed)}")
    print("  " + "-" * 40)
    print(f"  on the {len(all_changed)} changed Qs (avg of {REPEATS} answers/arm):")
    print(f"    WITHOUT graft : {summary['changed_subset']['without_graft_mean']}")
    print(f"    WITH graft    : {summary['changed_subset']['with_graft_mean']}")
    print(f"    improved {len(imp)} | regressed {len(reg)} | unchanged {len(sm)}")
    print(f"  --> NET GRAFT effect on FULL {n_total}-Q set = {summary['full_set_effect_pp']:+} pp")
    print("-" * 78)
    for c in sorted(all_changed, key=lambda c: c["delta"], reverse=True):
        flag = "graftr" if c["graftr_in_topk"] else "displ."
        print(f"  [{c['cat']:<14} {flag}] {c['r_base']:.2f} -> {c['r_graft']:.2f}  "
              f"{c['delta']:+.2f}  {c['question'][:52]}")
    print("=" * 78)


if __name__ == "__main__":
    main()
