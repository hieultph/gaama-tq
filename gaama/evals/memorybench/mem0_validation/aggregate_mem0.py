"""
Aggregate MemoryArena results into the paper's Table 6 comparison.
==================================================================
Reads per-step logs for mem0 / sdk (GAAMA) / baseline (Full-Context) from
<task>/data/results/<system>/evaluation_log.jsonl, computes Q0-excluded
per-step means and the paper's half-splits, and writes a comparison vs the
reported cells with a PASS/FAIL verdict (±2.0 pp).

Usage:
  python aggregate_mem0.py --task group_travel
  python aggregate_mem0.py --task group_travel --systems mem0 mem0_noinfer sdk baseline
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

_HERE = Path(__file__).resolve().parent
_MEMBENCH = _HERE.parent
TOL = 2.0  # pp tolerance for VALIDATED verdict

# Per-task half-splits (step_idx sets, Q0 excluded) + reported Table 6 cells.
TASKS = {
    "group_travel": dict(
        subdir="group_travel",
        h1={1, 2, 3}, h2={4, 5, 6, 7}, h1_label="Q1-Q3", h2_label="Q4-Q7",
        paper={"Mem0": (75.6, 76.7), "GAAMA": (69.1, 73.2), "Full-Context": (69.9, 71.5),
               "HippoRAG": (69.4, 69.6), "A-Mem": (71.9, 75.5), "Nemori": (67.9, 68.7)},
    ),
    "webshopping": dict(
        subdir="webshopping",
        h1={1, 2}, h2={3, 4, 5}, h1_label="Q1-Q2", h2_label="Q3-Q5",
        paper={"Mem0": (72.1, 68.2), "GAAMA": (72.5, 72.4), "Full-Context": (68.1, 69.8),
               "HippoRAG": (64.1, 62.1), "A-Mem": (63.9, 45.2), "Nemori": (60.7, 61.3)},
    ),
    "progressive_search": dict(
        subdir="progressive_search",
        h1={1, 2, 3, 4}, h2={5, 6, 7, 8}, h1_label="Q1-Q4", h2_label="Q5-Q8",
        paper={"Mem0": (67.8, 72.6), "GAAMA": (72.7, 81.4), "Full-Context": (71.7, 81.3),
               "HippoRAG": (2.4, 2.2), "A-Mem": (73.2, 82.0), "Nemori": (0.7, 0.6)},
    ),
}

# result-dir name -> paper system label
SYS_LABEL = {"mem0": "Mem0", "sdk": "GAAMA", "baseline": "Full-Context"}


def _load(path: Path) -> List[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _mean(rows: List[dict], steps: Optional[set]) -> Optional[float]:
    vals = [r["reward"] for r in rows if (steps is None or r["step_idx"] in steps)]
    return 100.0 * sum(vals) / len(vals) if vals else None


def _per_step(rows: List[dict]) -> Dict[int, tuple]:
    by: Dict[int, List[float]] = {}
    for r in rows:
        by.setdefault(r["step_idx"], []).append(r["reward"])
    return {s: (100.0 * sum(v) / len(v), len(v)) for s, v in sorted(by.items())}


def _fmt(x: Optional[float]) -> str:
    return f"{x:.1f}" if x is not None else "  - "


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(TASKS))
    ap.add_argument("--systems", nargs="+", default=["mem0", "sdk", "baseline"])
    args = ap.parse_args()

    spec = TASKS[args.task]
    task_dir = _MEMBENCH / spec["subdir"]
    h1, h2 = spec["h1"], spec["h2"]
    paper = spec["paper"]

    loaded = {}
    for sysname in args.systems:
        rows = _load(task_dir / "data" / "results" / sysname / "evaluation_log.jsonl")
        if rows:
            loaded[sysname] = rows

    ent_counts = {s: len(set(r["entry_id"] for r in rows)) for s, rows in loaded.items()}
    max_ent = max(ent_counts.values()) if ent_counts else 0
    mem_ent = ent_counts.get("mem0", 0)
    incomplete = "mem0" in ent_counts and mem_ent < max_ent

    lines: List[str] = []
    lines.append(f"# Table 6 comparison — {args.task}")
    lines.append("")
    lines.append(f"Half-splits (Q0 excluded): {spec['h1_label']} = steps {sorted(h1)}, "
                 f"{spec['h2_label']} = steps {sorted(h2)}.  Tolerance = ±{TOL} pp.")
    lines.append("")
    if incomplete:
        lines.append(f"> **PRELIMINARY / INCOMPLETE** — mem0 covers **{mem_ent}/{max_ent}** entries "
                     f"(run cut short by OSError file-handle leak + credit exhaustion; the tail may be "
                     f"embedding-degraded). Numbers below are NOT final — a clean full re-run is required "
                     f"for the verdict. GAAMA/Full-Context rows are full ({max_ent} entries).")
        lines.append("")
    lines.append(f"| System (run) | n | Overall(Q1+) | {spec['h1_label']} | {spec['h2_label']} | "
                 f"paper {spec['h1_label']} | paper {spec['h2_label']} | ΔH1 | ΔH2 | verdict |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")

    verdicts = {}
    for sysname, rows in loaded.items():
        label = SYS_LABEL.get(sysname, sysname)
        n1 = sum(1 for r in rows if r["step_idx"] in h1)
        n2 = sum(1 for r in rows if r["step_idx"] in h2)
        ov = _mean(rows, None if False else set(range(1, 999)))  # Q0 excluded
        r1, r2 = _mean(rows, h1), _mean(rows, h2)
        p = paper.get(label)
        p1, p2 = (p if p else (None, None))
        d1 = (r1 - p1) if (r1 is not None and p1 is not None) else None
        d2 = (r2 - p2) if (r2 is not None and p2 is not None) else None
        verdict = ""
        if d1 is not None and d2 is not None:
            ok = abs(d1) <= TOL and abs(d2) <= TOL
            verdict = "PASS" if ok else "FAIL"
            verdicts[label] = verdict
        lines.append(
            f"| {label} ({sysname}) | {n1+n2} | {_fmt(ov)} | {_fmt(r1)} | {_fmt(r2)} | "
            f"{_fmt(p1)} | {_fmt(p2)} | {('%+.1f'%d1) if d1 is not None else '-'} | "
            f"{('%+.1f'%d2) if d2 is not None else '-'} | {verdict} |"
        )

    # Per-step trajectory (validates the paper's Q1->Q7 monotone claim for Mem0)
    lines.append("")
    lines.append("## Per-step mean reward (×100), n in parens")
    lines.append("")
    all_steps = sorted({s for rows in loaded.values() for s in _per_step(rows)})
    header = "| step | " + " | ".join(SYS_LABEL.get(s, s) for s in loaded) + " |"
    lines.append(header)
    lines.append("|" + "---|" * (len(loaded) + 1))
    for st in all_steps:
        cells = []
        for sysname, rows in loaded.items():
            ps = _per_step(rows).get(st)
            cells.append(f"{ps[0]:.1f} ({ps[1]})" if ps else "-")
        lines.append(f"| {st} | " + " | ".join(cells) + " |")

    # Verdict paragraph
    lines.append("")
    lines.append("## Verdict")
    lines.append("")
    if "Mem0" in verdicts:
        mem_rows = loaded.get("mem0", [])
        r1, r2 = _mean(mem_rows, h1), _mean(mem_rows, h2)
        p1, p2 = paper["Mem0"]
        claim = ""
        if args.task == "group_travel" and "GAAMA" in loaded and "baseline" in loaded:
            g1, g2 = _mean(loaded["sdk"], h1), _mean(loaded["sdk"], h2)
            f1, f2 = _mean(loaded["baseline"], h1), _mean(loaded["baseline"], h2)
            beats = (r1 is not None and g1 is not None and f1 is not None
                     and r1 > g1 and r2 > g2 and r1 > f1 and r2 > f2)
            claim = f"  Qualitative 'Mem0 > GAAMA & > Full-Context on both halves': {'HOLDS' if beats else 'BROKEN'}."
        prelim = f"(PRELIMINARY, {mem_ent}/{max_ent} entries) " if incomplete else ""
        lines.append(
            f"{prelim}**Mem0 reproduced {spec['h1_label']}={_fmt(r1)} / {spec['h2_label']}={_fmt(r2)}** "
            f"vs paper {p1}/{p2} → **{verdicts['Mem0']}** (|Δ|≤{TOL} pp).{claim}")
    else:
        lines.append("_No mem0 results found yet — run `run_mem0.py --task " + args.task + "` first._")

    out_dir = _HERE / "results" / "_reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = out_dir / f"table6_{args.task}.md"
    report.write_text("\n".join(lines), encoding="utf-8")

    print("\n".join(lines))
    print(f"\n[written] {report}", flush=True)


if __name__ == "__main__":
    main()
