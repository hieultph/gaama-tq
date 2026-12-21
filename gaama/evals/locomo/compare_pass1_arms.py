"""Paired comparison of two run_pass1_only.py arms.

Pairs questions on (sample_id, question text) so a run with a different
question count still compares cleanly, then reports:
  * overall mean per arm and the paired delta (B - A) in pp
  * a paired bootstrap 95% CI and two-sided p for the delta
  * per-category and per-conversation deltas
  * how many questions actually moved (improved / regressed / tied)

    python compare_pass1_arms.py data/pass1_only/semantic data/pass1_only/ppr0.1
    python compare_pass1_arms.py <A> <B> --label-a Semantic --label-b "PPR 0.1"
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

CAT_ORDER = ["cat1_factual", "cat2_temporal", "cat3_inference", "cat4_detailed"]


def _load(arm_dir: Path, key_mode: str) -> Tuple[Dict[Tuple, dict], dict]:
    """key_mode 'idx' pairs on (sample_id, question_idx) -- exact and lossless when
    both arms were produced by this script off the same dataset ordering.
    'text' pairs on (sample_id, question) -- use when the arms came from different
    harnesses and the index ordering cannot be trusted; it drops duplicate texts."""
    res_path = arm_dir / "results.jsonl"
    if not res_path.exists():
        raise FileNotFoundError(f"no results.jsonl in {arm_dir}")
    rows: Dict[Tuple, dict] = {}
    dupes = 0
    with res_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if key_mode == "idx":
                key = (r["sample_id"], r["question_idx"])
            else:
                key = (r["sample_id"], r["question"].strip())
            if key in rows:
                dupes += 1
                continue
            rows[key] = r
    summary = {}
    sum_path = arm_dir / "summary.json"
    if sum_path.exists():
        summary = json.loads(sum_path.read_text(encoding="utf-8"))
    if dupes:
        print(f"  note: {dupes} duplicate {key_mode} keys in {arm_dir.name}, "
              f"kept first of each")
    return rows, summary


def _boot(deltas: List[float], iters: int, seed: int) -> Tuple[float, float, float]:
    """Paired bootstrap over per-question deltas -> (lo, hi, two-sided p)."""
    rng = random.Random(seed)
    n = len(deltas)
    means: List[float] = []
    for _ in range(iters):
        s = 0.0
        for _ in range(n):
            s += deltas[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo = means[int(0.025 * iters)]
    hi = means[int(0.975 * iters) - 1]
    n_le = sum(1 for m in means if m <= 0.0)
    p = 2.0 * min(n_le, iters - n_le) / iters
    return lo, hi, min(p, 1.0)


def _cfg_line(summary: dict) -> str:
    c = summary.get("config", {})
    if not c:
        return "(no summary.json)"
    mode = "semantic-only" if c.get("semantic_only") else (
        f"ppr={c.get('ppr_score_weight')} sim={c.get('sim_score_weight')} "
        f"depth={c.get('expansion_depth')}")
    b = c.get("budget", {})
    return (f"{mode} | budget {b.get('facts')}F/{b.get('reflections')}R/"
            f"{b.get('skills')}S/{b.get('episodes')}E | words {c.get('max_memory_words')} "
            f"| belief {c.get('belief')} | {c.get('llm_model')}/{c.get('eval_model')} "
            f"temp {c.get('temperature')}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("arm_a", type=Path, help="Baseline arm dir (the 'A' / reference arm)")
    ap.add_argument("arm_b", type=Path, help="Comparison arm dir")
    ap.add_argument("--label-a", default=None)
    ap.add_argument("--label-b", default=None)
    ap.add_argument("--key", choices=["idx", "text"], default="idx",
                    help="Pair questions on (sample_id, question_idx) [default] or on "
                         "(sample_id, question text)")
    ap.add_argument("--iters", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="Write the comparison as JSON")
    args = ap.parse_args()

    la = args.label_a or args.arm_a.name
    lb = args.label_b or args.arm_b.name

    rows_a, sum_a = _load(args.arm_a, args.key)
    rows_b, sum_b = _load(args.arm_b, args.key)
    common = sorted(set(rows_a) & set(rows_b))
    if not common:
        raise SystemExit("no questions in common between the two arms")
    if args.key == "idx":
        mismatched = [k for k in common
                      if rows_a[k]["question"].strip() != rows_b[k]["question"].strip()]
        if mismatched:
            raise SystemExit(
                f"{len(mismatched)} index-paired questions have different text between arms "
                f"(e.g. {mismatched[0]}) -- the arms are not index-aligned, rerun with --key text")

    print("=" * 78)
    print(f"PAIRED COMPARISON   B - A   (positive = {lb} better)")
    print(f"  A = {la:<22} {args.arm_a}")
    print(f"      {_cfg_line(sum_a)}")
    print(f"  B = {lb:<22} {args.arm_b}")
    print(f"      {_cfg_line(sum_b)}")
    print(f"  n(A)={len(rows_a)}  n(B)={len(rows_b)}  paired={len(common)}")
    print("=" * 78)

    deltas: List[float] = []
    a_vals: List[float] = []
    b_vals: List[float] = []
    bycat: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    byconv: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    improved = regressed = tied = 0
    for key in common:
        ra, rb = rows_a[key], rows_b[key]
        va, vb = float(ra["reward"]), float(rb["reward"])
        a_vals.append(va)
        b_vals.append(vb)
        deltas.append(vb - va)
        bycat[ra["question_type"]].append((va, vb))
        byconv[ra["sample_id"]].append((va, vb))
        if vb > va:
            improved += 1
        elif vb < va:
            regressed += 1
        else:
            tied += 1

    mean_a = statistics.mean(a_vals)
    mean_b = statistics.mean(b_vals)
    delta_pp = 100.0 * (mean_b - mean_a)
    lo, hi, p = _boot(deltas, args.iters, args.seed)

    print(f"\n{la:<24} {mean_a:.4f}")
    print(f"{lb:<24} {mean_b:.4f}")
    print(f"{'paired delta (B-A)':<24} {delta_pp:+.2f} pp")
    print(f"{'bootstrap 95% CI':<24} [{100 * lo:+.2f}, {100 * hi:+.2f}] pp "
          f"({args.iters} resamples)")
    print(f"{'two-sided p':<24} {p:.3f}   "
          f"{'EXCLUDES zero' if lo > 0 or hi < 0 else 'includes zero'}")

    moved = improved + regressed
    print(f"\nquestions moved: {moved}/{len(common)} ({100 * moved / len(common):.1f}%)  "
          f"[{improved} improved / {regressed} regressed / {tied} tied]")

    print("\nby category                  A        B      delta")
    cats = [c for c in CAT_ORDER if c in bycat] + [c for c in sorted(bycat) if c not in CAT_ORDER]
    cat_out = {}
    for c in cats:
        pairs = bycat[c]
        ma = statistics.mean(x for x, _ in pairs)
        mb = statistics.mean(y for _, y in pairs)
        cat_out[c] = {"a": ma, "b": mb, "delta_pp": 100 * (mb - ma), "n": len(pairs)}
        print(f"  {c:<22} {ma:.4f}  {mb:.4f}  {100 * (mb - ma):+6.2f} pp  (n={len(pairs)})")

    print("\nby conversation              A        B      delta")
    conv_out = {}
    for c in sorted(byconv):
        pairs = byconv[c]
        ma = statistics.mean(x for x, _ in pairs)
        mb = statistics.mean(y for _, y in pairs)
        conv_out[c] = {"a": ma, "b": mb, "delta_pp": 100 * (mb - ma), "n": len(pairs)}
        print(f"  {c:<22} {ma:.4f}  {mb:.4f}  {100 * (mb - ma):+6.2f} pp  (n={len(pairs)})")

    if args.out:
        payload = {
            "arm_a": {"label": la, "dir": str(args.arm_a), "mean": mean_a,
                      "n_total": len(rows_a), "config": sum_a.get("config", {})},
            "arm_b": {"label": lb, "dir": str(args.arm_b), "mean": mean_b,
                      "n_total": len(rows_b), "config": sum_b.get("config", {})},
            "paired_n": len(common),
            "delta_pp": delta_pp,
            "ci95_pp": [100 * lo, 100 * hi],
            "p_two_sided": p,
            "bootstrap_iters": args.iters,
            "moved": {"improved": improved, "regressed": regressed, "tied": tied},
            "by_category": cat_out,
            "by_conversation": conv_out,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
