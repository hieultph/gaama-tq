"""Does gaama LIVE retrieval on the baseline DB reproduce the STORED retrieval?

Tests the claim that isolate-78.3 (stored retrieval) vs graft-77.6 (live retrieval)
differ because of a retrieval-reproduction gap. If live == stored, there is NO gap
and that ~0.5pp is just noise/prompt.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

_LOC = Path(__file__).resolve().parent
sys.path.insert(0, str(_LOC.parent.parent.parent)); sys.path.insert(0, str(_LOC))
from config import (PPR_BUDGET, PPR_WEIGHT, PPR_SIM_WEIGHT, PPR_EXPANSION_DEPTH,
                    MAX_MEMORY_WORDS, DATA_PATH)  # noqa: E402
from run_graft_react import _make_sdk, DB_NAME, AGENT_ID, USER_ID  # noqa: E402
from locomo_eval import _trim_memory_pack  # noqa: E402
from gaama.core import QueryFilters  # noqa: E402

BASE_DIR = _LOC / "data" / "graft_ablation_fixed" / "_base"
STORED = _LOC.parent.parent.parent / "evals" / "locomo_sdk" / "data" / "retrieve_evaluate_progress.json"
PER_CONV = 8


def bullets(text):
    return set(l.strip()[2:].strip() for l in text.splitlines() if l.strip().startswith("- "))


def live_text(sdk, q, filters):
    pack = sdk.retrieve(q, filters=filters, budget=PPR_BUDGET, sources="ltm",
                        ppr_score_weight=PPR_WEIGHT, sim_score_weight=PPR_SIM_WEIGHT,
                        semantic_only=False, expansion_depth=PPR_EXPANSION_DEPTH,
                        max_memory_words=MAX_MEMORY_WORDS)
    pack = _trim_memory_pack(pack, MAX_MEMORY_WORDS, budget=PPR_BUDGET)
    return pack.to_text(include_citations=False).strip()


def main():
    rows = json.loads(STORED.read_text(encoding="utf-8", errors="replace"))["results"]
    by_conv = {}
    for r in rows:
        by_conv.setdefault(r["sample_id"], []).append(r)
    sample = []
    for sid, rs in by_conv.items():
        sample.extend(rs[:PER_CONV])

    sdk = _make_sdk(BASE_DIR)

    def one(r):
        sid = r["sample_id"]
        filters = QueryFilters(agent_id=AGENT_ID, user_id=USER_ID, task_id=sid)
        stored = r.get("retrieved_memory", "")
        live = live_text(sdk, r["question"], filters)
        bs, bl = bullets(stored), bullets(live)
        inter = len(bs & bl); union = len(bs | bl) or 1
        return {"sid": sid, "q": r["question"], "exact": stored.strip() == live.strip(),
                "jaccard": round(inter / union, 3),
                "n_stored": len(bs), "n_live": len(bl), "shared": inter}

    out = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for f in as_completed([pool.submit(one, r) for r in sample]):
            out.append(f.result())

    n = len(out)
    exact = sum(o["exact"] for o in out)
    mj = round(sum(o["jaccard"] for o in out) / n, 3)
    mshare = round(sum(o["shared"] for o in out) / n, 1)
    mstored = round(sum(o["n_stored"] for o in out) / n, 1)
    mlive = round(sum(o["n_live"] for o in out) / n, 1)
    print("=" * 74)
    print(f"STORED (paper SDK) vs LIVE (gaama) retrieval on the SAME baseline DB, n={n}")
    print("-" * 74)
    print(f"  exact text match : {exact}/{n} ({100*exact/n:.0f}%)")
    print(f"  mean Jaccard(bullet sets) : {mj}   (1.0 = identical item sets)")
    print(f"  mean shared bullets: {mshare}  (stored avg {mstored}, live avg {mlive})")
    print("-" * 74)
    print("  lowest-overlap examples:")
    for o in sorted(out, key=lambda x: x["jaccard"])[:6]:
        print(f"    J={o['jaccard']:.2f} shared={o['shared']}/{o['n_stored']}(stored) "
              f"[{o['sid']}] {o['q'][:50]}")
    print("=" * 74)
    (_LOC / "data" / "compare_stored_vs_live.json").write_text(
        json.dumps({"n": n, "exact": exact, "mean_jaccard": mj, "rows": out}, indent=2),
        encoding="utf-8")


if __name__ == "__main__":
    main()
