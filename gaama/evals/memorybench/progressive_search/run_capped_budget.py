"""
Re-run of the 2026-11-11 1000-word-capped GAAMA Progressive Search eval under a
NEW retrieval budget: 40 facts / 8 reflections / 240 episodes (skills 0).

Everything else is identical to the 2026-11-11 `sdk_capped` run:
  gpt-4o-mini answer+judge (temp 0), text-embedding-3-small, ppr 0.1 / sim 1.0,
  MAX_MEMORY_WORDS = 1000 enforced by pack.trim_by_words(1000, budget=BUDGET),
  which distributes removal PROPORTIONALLY to the budget caps -- so the new
  budget also re-weights how the 1000 words are divided across kinds.

Writes to data/results/<--output> (default sdk_capped_b40r8e240) so the existing
sdk_capped / paper logs are never touched by cleanup().

Usage:
    python run_ps_b40r8e240.py                 # full 221 entries
    python run_ps_b40r8e240.py --limit 10      # smoke
    python run_ps_b40r8e240.py --entry-id 214  # single entry
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

_TASK_DIR = Path(__file__).resolve().parent
REPO = _TASK_DIR.parents[3]          # the directory that holds `gaama/`
PS = _TASK_DIR
for p in (str(REPO), str(PS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from gaama.core import RetrievalBudget  # noqa: E402
from config import (  # noqa: E402
    DATA_PATH, DATA_DIR, DB_NAME, LLM_MODEL, EVAL_MODEL,
    PPR_WEIGHT, SIM_WEIGHT, MAX_MEMORY_WORDS,
)
from progressive_search_eval import (  # noqa: E402
    load_dataset, compute_summary, ProgressiveSearchSDKEval,
)

sys.path.insert(0, str(REPO / "gaama" / "evals" / "memorybench" / "mem0_validation"))
from mem0_backend import UsageMeter  # noqa: E402

# --- the requested budget -------------------------------------------------
NEW_BUDGET = RetrievalBudget(
    max_facts=40,
    max_reflections=8,
    max_episodes=240,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--entry-id", type=int, default=None)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--max-words", type=int, default=MAX_MEMORY_WORDS)
    ap.add_argument("--output", type=str, default="sdk_capped_b40r8e240")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    dataset = load_dataset(DATA_PATH)
    if args.entry_id is not None:
        dataset = [e for e in dataset if int(e["id"]) == args.entry_id]
        if not dataset:
            raise SystemExit(f"entry id not found: {args.entry_id}")
    elif args.limit:
        dataset = dataset[: args.limit]

    out_dir = PS / "data" / "results" / args.output
    assert out_dir.name not in {"sdk", "sdk_capped"}, "refusing to overwrite a canonical log"

    print("=" * 72, flush=True)
    print("MemoryBench Progressive Search - GAAMA, 1000-word capped, NEW BUDGET", flush=True)
    print(f"  entries   : {len(dataset)}  ({sum(len(e['questions']) for e in dataset)} steps)", flush=True)
    print(f"  budget    : facts={NEW_BUDGET.max_facts} reflections={NEW_BUDGET.max_reflections} "
          f"episodes={NEW_BUDGET.max_episodes}", flush=True)
    print(f"  max_words : {args.max_words} (proportional trim_by_words, budget-weighted)", flush=True)
    print(f"  ppr/sim   : {PPR_WEIGHT} / {SIM_WEIGHT}   workers: {args.workers}", flush=True)
    print(f"  output    : {out_dir}", flush=True)
    print("=" * 72, flush=True)

    ev = ProgressiveSearchSDKEval(
        data_dir=DATA_DIR,
        llm_model=LLM_MODEL,
        eval_model=EVAL_MODEL,
        db_name=DB_NAME,
        budget=NEW_BUDGET,
        ppr_weight=PPR_WEIGHT,
        sim_weight=SIM_WEIGHT,
        max_memory_words=args.max_words,
        semantic_only=False,
        max_workers=args.workers,
        output_dir=out_dir,
    )

    t0 = time.time()
    with UsageMeter() as um:
        results = ev.run(dataset)
    elapsed = time.time() - t0

    if results:
        compute_summary(results)

    usage = um.summary()
    usage.update({
        "task": "progressive_search",
        "budget": {"facts": NEW_BUDGET.max_facts, "reflections": NEW_BUDGET.max_reflections,
                   "episodes": NEW_BUDGET.max_episodes},
        "max_memory_words": args.max_words,
        "entries": len(dataset),
        "steps": len(results),
        "elapsed_s": round(elapsed, 1),
        "note": "GAAMA 1000-word capped (trim_by_words, budget-proportional); "
                "budget 40f/8r/0s/240e; gpt-4o-mini $0.15/$0.60 per 1M, emb $0.02/1M",
    })
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "usage.json").write_text(json.dumps(usage, indent=2), encoding="utf-8")
    print("\nUSAGE " + json.dumps(usage), flush=True)


if __name__ == "__main__":
    main()
