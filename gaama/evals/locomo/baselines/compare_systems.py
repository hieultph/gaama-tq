"""Comparative results: GAAMA vs MAGMA vs HyperMem on LoCoMo-10.

All three are scored under GAAMA's identical protocol (gpt-4o-mini answerer +
fractional judge + 1000-word budget + text-embedding-3-small); only memory
construction + retrieval differ. Reads per-conversation jsonl (GAAMA schema),
computes per-category + overall micro mean-reward x100, per-conversation means,
and paired t-tests vs GAAMA (per-conversation as the independent unit, n=10 —
the same significance protocol the paper uses).
"""
from __future__ import annotations

import glob
import json
import statistics
from collections import defaultdict
from pathlib import Path

from scipy import stats  # type: ignore

HARNESS = Path(__file__).resolve().parent
GAAMA_GLOB = str(HARNESS.parent / "data/results/conv-*_ppr.jsonl")
SYSTEMS = {
    "GAAMA (PPR, measured)": GAAMA_GLOB,
    "MAGMA": str(HARNESS / "data/results/magma/conv-*.jsonl"),
    "HyperMem": str(HARNESS / "data/results/hypermem/conv-*.jsonl"),
}
CATS = {1: "Multi-hop", 2: "Temporal", 3: "Open-Domain", 4: "Single-Hop"}


def load(glob_pat):
    rows = []
    for f in glob.glob(glob_pat):
        for line in open(f, encoding="utf-8"):
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def per_category(rows):
    bc = defaultdict(list)
    for r in rows:
        if r.get("category") in CATS:
            bc[r["category"]].append(float(r["reward"]))
    out = {CATS[c]: (100 * sum(bc[c]) / len(bc[c]) if bc[c] else None) for c in CATS}
    allv = [v for c in CATS for v in bc[c]]
    out["Overall"] = 100 * sum(allv) / len(allv) if allv else None
    out["N"] = len(allv)
    return out


def per_conv_overall(rows):
    bs = defaultdict(list)
    for r in rows:
        if r.get("category") in CATS:
            bs[r["sample_id"]].append(float(r["reward"]))
    return {sid: 100 * sum(v) / len(v) for sid, v in bs.items()}


def main():
    data = {name: load(pat) for name, pat in SYSTEMS.items()}
    cats = {name: per_category(rows) for name, rows in data.items()}
    convs = {name: per_conv_overall(rows) for name, rows in data.items()}

    cols = ["Multi-hop", "Temporal", "Open-Domain", "Single-Hop", "Overall", "N"]
    print("\n## LoCoMo-10 — mean reward x100 (identical GAAMA protocol)\n")
    hdr = f"| {'System':22} | " + " | ".join(f"{c:11}" for c in cols) + " |"
    print(hdr); print("|" + "-" * (len(hdr) - 2) + "|")
    for name in SYSTEMS:
        c = cats[name]
        cells = []
        for col in cols:
            v = c.get(col)
            cells.append(f"{v:11.1f}" if isinstance(v, float) else f"{str(v):11}")
        print(f"| {name:22} | " + " | ".join(cells) + " |")

    # paired t-tests vs GAAMA (per-conversation unit)
    g = convs["GAAMA (PPR, measured)"]
    print("\n## Paired t-test vs GAAMA (per-conversation, n=10)\n")
    for name in SYSTEMS:
        if name.startswith("GAAMA"):
            continue
        b = convs[name]
        ids = sorted(set(g) & set(b))
        if len(ids) < 2:
            print(f"  {name}: insufficient overlap ({len(ids)} convs)"); continue
        gv = [g[i] for i in ids]; bv = [b[i] for i in ids]
        diffs = [a - c for a, c in zip(gv, bv)]
        t, p = stats.ttest_rel(gv, bv)
        wins = sum(1 for d in diffs if d > 0)
        print(f"  GAAMA vs {name}: mean diff +{statistics.mean(diffs):.1f}pp, "
              f"GAAMA wins {wins}/{len(ids)} convs, t={t:.2f}, p={p:.4g}")

    out = {"per_category": cats, "per_conversation_overall": convs}
    (HARNESS / "data/results/COMPARISON.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved data/results/COMPARISON.json")


if __name__ == "__main__":
    main()
