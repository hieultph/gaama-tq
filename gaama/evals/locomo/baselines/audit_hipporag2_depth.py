"""Re-score saved HippoRAG 2 rankings at a smaller reader depth.

This is an audit utility, not a new retrieval run. It reconstructs the ranked
episode list from saved GAAMA-format result rows, keeps the first K episodes,
and reuses the exact GAAMA answer and judge bridge.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from common import aggregate as agg  # noqa: E402
from common import gaama_bridge as gb  # noqa: E402
from run_hipporag2_locomo import _usage_delta  # noqa: E402


def parse_rendered_episodes(memory_text: str) -> list[str]:
    """Reverse ``MemoryPack.to_text`` for an episodes-only pack."""
    episodes: list[str] = []
    current: list[str] = []
    for line in memory_text.splitlines():
        if line.startswith("## "):
            continue
        if line.startswith("- "):
            if current:
                episodes.append("\n".join(current))
            current = [line[2:]]
        elif current:
            current.append(line)
    if current:
        episodes.append("\n".join(current))
    return episodes


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--top-k", type=int, required=True)
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    if args.top_k < 0:
        raise ValueError("--top-k must be non-negative (0 keeps the full saved context)")

    source_files = sorted(args.source_results.glob("conv-*.jsonl"))
    if len(source_files) != 10:
        raise RuntimeError(f"Expected 10 source result files, found {len(source_files)}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_results: list[dict] = []
    before = gb._LLM.usage_snapshot()
    for source_file in source_files:
        source_rows = _read_jsonl(source_file)

        def evaluate(source: dict) -> dict:
            ranked = parse_rendered_episodes(source["retrieved_memory"])
            if args.top_k and len(ranked) < args.top_k:
                raise RuntimeError(
                    f"{source['sample_id']}:{source['question_idx']} has only {len(ranked)} saved items"
                )
            selected = ranked if args.top_k == 0 else ranked[: args.top_k]
            return gb.eval_question(
                source["sample_id"],
                int(source["question_idx"]),
                int(source["category"]),
                source["question_type"],
                source["question"],
                source["answer"],
                selected,
            )

        evaluated: list[dict] = []
        with ThreadPoolExecutor(max_workers=min(args.workers, len(source_rows))) as pool:
            futures = [pool.submit(evaluate, row) for row in source_rows]
            for future in as_completed(futures):
                evaluated.append(future.result())
        evaluated.sort(key=lambda row: int(row["question_idx"]))
        agg.write_conversation(evaluated, args.output_dir, source_file.stem)
        all_results.extend(evaluated)
        reward = sum(float(row["reward"]) for row in evaluated) / len(evaluated)
        print(f"[{source_file.stem}] n={len(evaluated)} reward={reward:.4f}", flush=True)

    depth_label = "full-context repeat" if args.top_k == 0 else f"top-{args.top_k}"
    row = agg.print_report(all_results, f"HippoRAG 2 {depth_label}")
    agg.save_summary(row, args.output_dir, f"HippoRAG 2 {depth_label}")
    usage = _usage_delta(gb._LLM.usage_snapshot(), before)
    (args.output_dir / "usage.json").write_text(json.dumps(usage, indent=2), encoding="utf-8")
    (args.output_dir / "manifest.json").write_text(
        json.dumps(
            {
                "source_results": str(args.source_results.resolve()),
                "top_k": args.top_k,
                "workers": args.workers,
                "answer_prompt": "gaama/prompts/answer_from_memory.md",
                "judge": "gaama/evals/locomo/locomo_eval.py::_compute_hypothesis_reward",
                "model": "gpt-4o-mini",
                "temperature": 0,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
