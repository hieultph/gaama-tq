"""Aggregation + output for baseline runs — reuses GAAMA's own summary code.

Writes per-conversation jsonl in the EXACT schema of
gaama/evals/locomo/data/results/conv-*_ppr.jsonl, so the paper's existing
significance / per-category analysis scripts apply unchanged. Also prints the
Table-3-style row (per-category mean reward x100 + micro overall).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

_LOCOMO_DIR = Path(__file__).resolve().parents[2]
if str(_LOCOMO_DIR) not in sys.path:
    sys.path.insert(0, str(_LOCOMO_DIR))

import locomo_eval as _le  # noqa: E402  (compute_summary, save_results_jsonl)

# LoCoMo category ids -> Table 3 column names (for display only).
_CAT_LABEL = {1: "Multi-hop", 2: "Temporal", 3: "Open-Domain", 4: "Single-Hop"}


def write_conversation(results: List[Dict[str, Any]], out_dir: Path, sample_id: str) -> None:
    _le.save_results_jsonl(results, out_dir / f"{sample_id}.jsonl")


def table3_row(all_results: List[Dict[str, Any]], system_name: str) -> Dict[str, Any]:
    """Per-category mean reward x100 (micro) + overall, matching the paper."""
    by_cat: Dict[int, List[float]] = {1: [], 2: [], 3: [], 4: []}
    for r in all_results:
        c = r.get("category")
        if c in by_cat:
            by_cat[c].append(float(r.get("reward", 0.0)))
    row = {"system": system_name}
    all_vals: List[float] = []
    for c in (1, 2, 3, 4):
        vals = by_cat[c]
        all_vals += vals
        row[_CAT_LABEL[c]] = round(100.0 * sum(vals) / len(vals), 1) if vals else None
        row[f"n_{c}"] = len(vals)
    row["Overall"] = round(100.0 * sum(all_vals) / len(all_vals), 2) if all_vals else None
    row["N"] = len(all_vals)
    return row


def print_report(all_results: List[Dict[str, Any]], system_name: str) -> Dict[str, Any]:
    _le.compute_summary(all_results)  # GAAMA's exact per-category / per-sample tables
    row = table3_row(all_results, system_name)
    print("\n" + "=" * 70)
    print(f"TABLE-3 ROW  [{system_name}]  (mean reward x100)")
    print("=" * 70)
    print(f"  Multi-hop={row['Multi-hop']}  Temporal={row['Temporal']}  "
          f"Open-Domain={row['Open-Domain']}  Single-Hop={row['Single-Hop']}  "
          f"Overall={row['Overall']}  (N={row['N']})")
    return row


def save_summary(row: Dict[str, Any], out_dir: Path, system_name: str) -> None:
    (out_dir / f"_summary_{system_name}.json").write_text(
        json.dumps(row, indent=2), encoding="utf-8")
