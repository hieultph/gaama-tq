"""Aggregate Luna results across systems, recomputing metrics from the persisted
per-conversation JSONL (source of truth) so numbers can't drift from a cached
summary. Writes results/combined_luna.json and prints the comparison table.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from collections import defaultdict

_HERE = Path(__file__).resolve().parent
RESULTS = _HERE / "results"
CATS = {1: "multi_hop", 2: "temporal", 3: "open_domain", 4: "single_hop"}
SYSTEMS = ["gaama", "mem0", "hypermem"]


def load_system(name: str):
    d = RESULTS / name
    if not d.exists():
        return None
    rows = []
    for p in sorted(d.glob("conv-*_luna.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        return None
    by_cat = defaultdict(list)
    by_conv = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(float(r["reward"]))
        by_conv[r["sample_id"]].append(float(r["reward"]))
    per_cat = {CATS.get(c, f"cat{c}"): round(100 * sum(v) / len(v), 1) for c, v in sorted(by_cat.items())}
    overall = round(100 * sum(float(r["reward"]) for r in rows) / len(rows), 1)
    per_conv = {k: round(100 * sum(v) / len(v), 1) for k, v in sorted(by_conv.items())}
    usage = {}
    for uf in ("usage_luna.json", "usage_luna_answerjudge.json"):
        fp = d / uf
        if fp.exists():
            usage = json.loads(fp.read_text(encoding="utf-8"))
    return {"n": len(rows), "overall": overall, "by_category": per_cat,
            "n_convs": len(by_conv), "by_conv": per_conv, "measured_usage": usage}


def main() -> None:
    combined = {}
    for s in SYSTEMS:
        r = load_system(s)
        if r:
            combined[s] = r
    (RESULTS / "combined_luna.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")

    print("\n=== GPT-5.6 Luna results (mean reward x100, computed from persisted JSONL) ===")
    hdr = f"{'System':<10}{'Multi':>8}{'Temporal':>10}{'OpenDom':>9}{'Single':>8}{'Overall':>9}{'N':>7}{'convs':>7}"
    print(hdr)
    for s in SYSTEMS:
        if s not in combined:
            continue
        c = combined[s]; bc = c["by_category"]
        print(f"{s:<10}{bc.get('multi_hop','-'):>8}{bc.get('temporal','-'):>10}"
              f"{bc.get('open_domain','-'):>9}{bc.get('single_hop','-'):>8}"
              f"{c['overall']:>9}{c['n']:>7}{c['n_convs']:>7}")
    print(f"\nWritten: {RESULTS / 'combined_luna.json'}")


if __name__ == "__main__":
    main()
