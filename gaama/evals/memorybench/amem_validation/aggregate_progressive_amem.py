"""Audit and aggregate A-Mem Progressive Search results for Table 6."""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

_HERE = Path(__file__).resolve().parent
_TASK_DIR = _HERE.parent / "progressive_search"
H1 = (1, 2, 3, 4)
H2 = (5, 6, 7, 8)
PAPER = (73.2, 82.0)
ARCHIVED_STEPS = {
    0: 0.68, 1: 70.68, 2: 72.08, 3: 74.48, 4: 75.65, 5: 80.71,
    6: 82.39, 7: 83.20, 8: 81.54, 9: 84.06, 10: 86.84, 11: 76.25,
    12: 97.50, 13: 83.33, 14: 100.00, 15: 100.00,
}


def _load(path: Path) -> List[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _step_stats(rows: Iterable[dict]) -> Dict[int, Tuple[float, int]]:
    grouped: Dict[int, List[float]] = defaultdict(list)
    for row in rows:
        grouped[int(row["step_idx"])].append(float(row["reward"]))
    return {step: (100 * sum(vals) / len(vals), len(vals)) for step, vals in sorted(grouped.items())}


def _macro(rows: Sequence[dict], steps: Sequence[int]) -> float:
    stats = _step_stats(rows)
    values = [stats[step][0] for step in steps if step in stats]
    return sum(values) / len(values)


def _cluster_ci(rows: Sequence[dict], steps: Sequence[int], draws: int = 5000) -> Tuple[float, float]:
    grouped: Dict[str, List[dict]] = defaultdict(list)
    for row in rows:
        grouped[str(row["entry_id"])].append(row)
    keys = sorted(grouped)
    rng = random.Random(20251002)
    values = []
    for _ in range(draws):
        sampled = []
        for key in rng.choices(keys, k=len(keys)):
            sampled.extend(grouped[key])
        values.append(_macro(sampled, steps))
    values.sort()
    return values[int(0.025 * draws)], values[int(0.975 * draws)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--amem",
        default=str(_TASK_DIR / "data" / "results" / "amem" / "evaluation_log.jsonl"),
    )
    args = parser.parse_args()
    path = Path(args.amem)
    if not path.exists():
        raise SystemExit(f"A-Mem results not found: {path}")

    rows = _load(path)
    dataset = _load(_TASK_DIR / "data" / "progressive_search.jsonl")
    expected_rows = sum(len(entry["questions"]) for entry in dataset)
    keys = [(str(row["entry_id"]), int(row["step_idx"])) for row in rows]
    expected_keys = {
        (str(entry["id"]), step_idx)
        for entry in dataset
        for step_idx, _ in enumerate(entry["questions"])
    }
    observed_keys = set(keys)
    memory_rows = [row for row in rows if int(row["step_idx"]) > 0]
    terminal = [
        row for row in rows
        if any(marker in str(row.get("justification", "")) for marker in (
            "LLM judge failed", "JSON parse failed after", "No hypothesis",
        ))
    ]

    h1, h2 = _macro(rows, H1), _macro(rows, H2)
    ci1, ci2 = _cluster_ci(rows, H1), _cluster_ci(rows, H2)
    duplicate_keys = len(keys) - len(observed_keys)
    missing_keys = expected_keys - observed_keys
    unexpected_keys = observed_keys - expected_keys
    invalid_rewards = sum(not 0 <= float(row["reward"]) <= 1 for row in rows)
    wordcap_violations = sum(int(row.get("retrieved_words", 0)) > 1000 for row in rows)
    complete = (
        len(rows) == expected_rows
        and not duplicate_keys
        and not missing_keys
        and not unexpected_keys
    )
    valid = complete and not invalid_rewards and not wordcap_violations and not terminal
    verdict = "PASS" if valid and abs(h1 - PAPER[0]) <= 2 and abs(h2 - PAPER[1]) <= 2 else "FAIL"
    pooled = 100 * sum(float(row["reward"]) for row in memory_rows) / len(memory_rows)

    lines = [
        "# A-Mem Table 6 audit - Progressive Search",
        "",
        f"Status: **{'COMPLETE' if complete else 'INCOMPLETE'}**",
        "",
        "## Integrity",
        "",
        f"- entries={len(set(key[0] for key in keys))}/{len(dataset)}",
        f"- rows={len(rows)}/{expected_rows}",
        f"- duplicate_keys={duplicate_keys}",
        f"- missing_keys={len(missing_keys)}",
        f"- unexpected_keys={len(unexpected_keys)}",
        f"- invalid_rewards={invalid_rewards}",
        f"- wordcap_violations={wordcap_violations}",
        f"- zero_hit_memory_rows={sum(int(row.get('amem_num_hits', 0)) == 0 for row in memory_rows)}",
        f"- terminal_scoring_errors={len(terminal)}",
        "",
        "## Table 6 (equal-step macro means; Q0 excluded)",
        "",
        "| System | Q1-Q4 | Q5-Q8 | Paper | Delta |",
        "|---|---:|---:|---:|---:|",
        f"| A-Mem | {h1:.1f} | {h2:.1f} | {PAPER[0]:.1f} / {PAPER[1]:.1f} | "
        f"{h1-PAPER[0]:+.1f} / {h2-PAPER[1]:+.1f} |",
        "",
        f"Exact macro values: **{h1:.4f} / {h2:.4f}**. Q1+ pooled mean: **{pooled:.4f}**.",
        f"Entry-clustered 95% CI: Q1-Q4 [{ci1[0]:.1f}, {ci1[1]:.1f}], "
        f"Q5-Q8 [{ci2[0]:.1f}, {ci2[1]:.1f}].",
        "",
        "## Per-step trajectory",
        "",
        "| Step | Reproduced | Archived | n | Delta |",
        "|---:|---:|---:|---:|---:|",
    ]
    for step, (mean, count) in _step_stats(rows).items():
        archived = ARCHIVED_STEPS.get(step)
        lines.append(f"| {step} | {mean:.2f} | {archived:.2f} | {count} | {mean-archived:+.2f} |")
    lines.extend([
        "",
        "## Verdict",
        "",
        f"**{verdict}** against the predeclared +/-2.0 percentage-point tolerance. "
        f"A-Mem reproduced at **{h1:.1f} / {h2:.1f}**, versus "
        f"**{PAPER[0]:.1f} / {PAPER[1]:.1f}** in the paper.",
    ])

    report_dir = _HERE / "results" / "_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "table6_progressive_search.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[written] {report_path}")


if __name__ == "__main__":
    main()
