"""
Mem0 MemoryArena validation runner (one task per process).
==========================================================
Usage:
  python run_mem0.py --task group_travel --limit 10 --workers 1      # calibrate
  python run_mem0.py --task group_travel --workers 4                 # full P0
  python run_mem0.py --task webshopping  --workers 4                 # P1
  python run_mem0.py --task progressive_search --workers 4           # P2
  python run_mem0.py --task group_travel --no-infer --output mem0_noinfer   # ablation

Writes per-step traces to  <task>/data/results/<output>/evaluation_log.jsonl
plus MANIFEST.md and usage.json in the same dir. Then run aggregate_mem0.py.
"""
from __future__ import annotations

import argparse
import importlib
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_MEMBENCH = _HERE.parent
_REPO_ROOT = _HERE.parents[3]  # mem0_validation -> memorybench -> evals -> gaama -> agentic-memory

TASKS = {
    "group_travel": dict(
        subdir="group_travel", mem0_mod="group_travel_mem0", cls="GroupTravelMem0Eval",
        eval_mod="group_travel_eval",
        data=lambda d: d / "data" / "group_travel_planner.jsonl",
    ),
    "progressive_search": dict(
        subdir="progressive_search", mem0_mod="progressive_search_mem0", cls="ProgressiveSearchMem0Eval",
        eval_mod="progressive_search_eval",
        data=lambda d: d / "data" / "progressive_search.jsonl",
    ),
    "webshopping": dict(
        subdir="webshopping", mem0_mod="webshopping_mem0", cls="WebShoppingMem0Eval",
        eval_mod="webshopping_eval",
        data=lambda d: _REPO_ROOT / "evals" / "memorybench" / "webshopping" / "data.jsonl",
    ),
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Mem0 MemoryArena validation runner")
    ap.add_argument("--task", required=True, choices=list(TASKS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--eval-model", type=str, default="gpt-4o-mini")
    ap.add_argument("--mem0-model", type=str, default="gpt-4o-mini")
    ap.add_argument("--data", type=str, default=None, help="Override dataset path")
    ap.add_argument("--output", type=str, default="mem0", help="results/<output> subdir")
    ap.add_argument("--no-infer", dest="infer", action="store_false", help="Disable mem0 LLM extraction (raw store)")
    ap.add_argument("--no-meter", dest="meter", action="store_false", help="Disable token/cost meter")
    ap.add_argument("--fresh", action="store_true",
                    help="Delete an existing checkpoint and start over (default: resume from it)")
    ap.set_defaults(infer=True, meter=True)
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")

    spec = TASKS[args.task]
    task_dir = _MEMBENCH / spec["subdir"]
    sys.path.insert(0, str(_HERE))
    sys.path.insert(0, str(task_dir))

    evalmod = importlib.import_module(spec["eval_mod"])
    mem0mod = importlib.import_module(spec["mem0_mod"])
    Cls = getattr(mem0mod, spec["cls"])
    from mem0_backend import UsageMeter

    data_path = Path(args.data) if args.data else spec["data"](task_dir)
    if not data_path.exists():
        raise SystemExit(f"Dataset not found: {data_path}")

    dataset = evalmod.load_dataset(data_path)
    if args.limit:
        dataset = dataset[:args.limit]

    output_dir = task_dir / "data" / "results" / args.output
    ckpt = output_dir / "checkpoint.jsonl"
    if args.fresh and ckpt.exists():
        ckpt.unlink()
        print(f"--fresh: removed {ckpt}", flush=True)
    resumed = ckpt.exists()
    evaluator = Cls(
        eval_model=args.eval_model, mem0_llm_model=args.mem0_model,
        top_k=args.top_k, infer=args.infer, max_workers=args.workers,
        output_dir=output_dir,
    )

    try:
        import mem0
        mem0_ver = getattr(mem0, "__version__", "unknown")
    except Exception as e:
        raise SystemExit(f"mem0 import failed: {e}")

    print("=" * 70, flush=True)
    print(f"Mem0 MemoryArena validation — task={args.task}", flush=True)
    print(f"  entries={len(dataset)}  workers={args.workers}  top_k={args.top_k}  infer={args.infer}", flush=True)
    print(f"  mem0={mem0_ver}  data={data_path}", flush=True)
    print(f"  output={output_dir}", flush=True)
    print("=" * 70, flush=True)

    meter = None
    t0 = time.time()
    if args.meter:
        try:
            meter = UsageMeter().__enter__()
        except Exception as e:
            print(f"[warn] usage meter disabled: {e}", flush=True)
            meter = None
    try:
        results = evaluator.run(dataset)
    finally:
        if meter is not None:
            meter.__exit__(None, None, None)
    elapsed = time.time() - t0

    if results:
        evalmod.compute_summary(results)

    usage = meter.summary() if meter is not None else {"note": "meter disabled"}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "usage.json").write_text(json.dumps(usage, indent=2), encoding="utf-8")

    manifest = [
        f"# Mem0 run manifest — {args.task}",
        "",
        f"- timestamp: {datetime.now().isoformat(timespec='seconds')}",
        f"- mem0 version: {mem0_ver}",
        f"- eval/judge model: {args.eval_model} (temp=0)",
        f"- mem0 extractor model: {args.mem0_model} (temp=0), embedder: text-embedding-3-small, store: chroma",
        f"- infer (LLM extraction): {args.infer}",
        f"- top_k: {args.top_k}   max_memory_words: {evaluator.max_memory_words}   workers: {args.workers}",
        f"- dataset: {data_path}  (entries={len(dataset)})",
        f"- result rows: {len(results)}",
        f"- wall-clock: {elapsed:.1f}s (this process only)",
        f"- resumed from checkpoint: {resumed}"
        + (" (usage/wall-clock cover this process only, not prior partial runs)" if resumed else ""),
        f"- usage: {json.dumps(usage)}",
        "",
        "Config reconstructed from gaama/evals/locomo/luna_run/run_mem0_luna.py "
        "(the only mem0 config in the repo). See PLAN.md §4.1 / §9 risk 1.",
    ]
    (output_dir / "MANIFEST.md").write_text("\n".join(manifest), encoding="utf-8")

    print(f"\nWrote {len(results)} rows + MANIFEST.md + usage.json to {output_dir}", flush=True)
    print(f"Next: python aggregate_mem0.py --task {args.task}", flush=True)


if __name__ == "__main__":
    main()
