"""Audit and aggregate A-Mem Group Travel results for Table 6."""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

_HERE = Path(__file__).resolve().parent
_TASK_DIR = _HERE.parent / "group_travel"
H1 = (1, 2, 3)
H2 = (4, 5, 6, 7)
PAPER = {"A-Mem": (71.9, 75.5), "GAAMA": (69.1, 73.2), "Full-Context": (69.9, 71.5)}
ARCHIVED_STEPS = {0: 66.87, 1: 70.73, 2: 71.59, 3: 73.47, 4: 74.80, 5: 74.84, 6: 75.81, 7: 76.43}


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


def _audit(rows: Sequence[dict], expected_entries: int, expected_rows: int) -> List[str]:
    keys = [(str(row["entry_id"]), int(row["step_idx"])) for row in rows]
    terminal = [row for row in rows if str(row.get("justification", "")).startswith("LLM judge failed")]
    return [
        f"entries={len(set(key[0] for key in keys))}/{expected_entries}",
        f"rows={len(rows)}/{expected_rows}",
        f"duplicate_keys={len(keys) - len(set(keys))}",
        f"invalid_rewards={sum(not 0 <= float(row['reward']) <= 1 for row in rows)}",
        f"wordcap_violations={sum(int(row.get('retrieved_words', 0)) > 1000 for row in rows)}",
        f"terminal_judge_failures={len(terminal)}",
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--amem", default=str(_TASK_DIR / "data" / "results" / "amem" / "evaluation_log.jsonl"))
    parser.add_argument("--gaama", default=str(
        _TASK_DIR / "reruns" / "2026-10-02_gaama_full_retry2" / "results" / "evaluation_log_complete.jsonl"
    ))
    parser.add_argument("--baseline", default=str(_TASK_DIR / "data" / "results" / "baseline" / "evaluation_log.jsonl"))
    args = parser.parse_args()

    paths = {"A-Mem": Path(args.amem), "GAAMA": Path(args.gaama), "Full-Context": Path(args.baseline)}
    loaded = {name: _load(path) for name, path in paths.items() if path.exists()}
    if "A-Mem" not in loaded:
        raise SystemExit(f"A-Mem results not found: {paths['A-Mem']}")

    dataset = _load(_TASK_DIR / "data" / "group_travel_planner.jsonl")
    expected_rows = sum(len(entry["questions"]) for entry in dataset)
    amem = loaded["A-Mem"]
    h1 = _macro(amem, H1)
    h2 = _macro(amem, H2)
    ci1 = _cluster_ci(amem, H1)
    ci2 = _cluster_ci(amem, H2)
    p1, p2 = PAPER["A-Mem"]
    complete = len(amem) == expected_rows and len({r["entry_id"] for r in amem}) == len(dataset)

    lines = [
        "# A-Mem Table 6 audit - Group Travel",
        "",
        f"Status: **{'COMPLETE' if complete else 'INCOMPLETE'}**",
        "",
        "## Integrity",
        "",
    ]
    lines.extend(f"- {item}" for item in _audit(amem, len(dataset), expected_rows))
    lines.extend([
        "",
        "## Table 6 (equal-step macro means; Q0 excluded)",
        "",
        "| System | Q1-Q3 | Q4-Q7 | Paper | Delta |",
        "|---|---:|---:|---:|---:|",
    ])
    for name, rows in loaded.items():
        x1, x2 = _macro(rows, H1), _macro(rows, H2)
        target = PAPER.get(name)
        target_text = f"{target[0]:.1f} / {target[1]:.1f}" if target else "-"
        delta = f"{x1-target[0]:+.1f} / {x2-target[1]:+.1f}" if target else "-"
        lines.append(f"| {name} | {x1:.1f} | {x2:.1f} | {target_text} | {delta} |")
    lines.extend([
        "",
        f"A-Mem clustered 95% CI: Q1-Q3 [{ci1[0]:.1f}, {ci1[1]:.1f}], "
        f"Q4-Q7 [{ci2[0]:.1f}, {ci2[1]:.1f}].",
        "",
        "## Per-step trajectory",
        "",
        "| Step | Reproduced | Archived | n | Delta |",
        "|---:|---:|---:|---:|---:|",
    ])
    for step, (mean, count) in _step_stats(amem).items():
        archived = ARCHIVED_STEPS.get(step)
        lines.append(f"| {step} | {mean:.2f} | {archived:.2f} | {count} | {mean-archived:+.2f} |")
    verdict = "PASS" if complete and abs(h1 - p1) <= 2 and abs(h2 - p2) <= 2 else "FAIL"
    lines.extend([
        "",
        "## Verdict",
        "",
        f"**{verdict}** against the predeclared +/-2.0 percentage-point reproduction tolerance. "
        f"A-Mem reproduced at **{h1:.1f} / {h2:.1f}**, versus **{p1:.1f} / {p2:.1f}** in the paper.",
    ])

    report_dir = _HERE / "results" / "_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "table6_group_travel.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[written] {report_path}")


if __name__ == "__main__":
    main()
