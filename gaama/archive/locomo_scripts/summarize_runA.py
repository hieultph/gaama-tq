"""Aggregate Run A (GRAFT enabled) stats across all conv-* run_logs.

Reports exactly the metrics requested:
  1. accuracy WITHOUT graft edit (baseline / vanilla)         -- overall + per category
  2. improvement DUE TO graft edit (final - baseline)         -- overall + per category
  3. total accuracy WITH graft (final)                        -- overall + per category
  4. how many questions fell under graft (flagged)
  5. how many questions correctly answered with graft         -- on the memoized set
Everything micro-averaged over all questions in all samples.
"""
from __future__ import annotations
import json, sys
from pathlib import Path

_FILE_DIR = Path(__file__).resolve().parent
DATA = _FILE_DIR / "data" / "graft_react"
CATS = ["cat1_factual", "cat2_temporal", "cat3_inference", "cat4_detailed"]


def main() -> None:
    logs = sorted(DATA.glob("conv-*/run_log.json"))
    if not logs:
        print("no run logs found under", DATA); sys.exit(1)

    all_p1, all_p3, all_rep = [], [], []      # pooled rows across samples
    per_sample = {}
    for lp in logs:
        d = json.loads(lp.read_text(encoding="utf-8"))
        sid = d["meta"]["sample_id"]
        p1 = {x["question_idx"]: x for x in d["pass1"]}
        p3 = {x["question_idx"]: x for x in d["pass3"]}
        rep = {x["question_idx"]: x for x in d["pass2_repairs"]}
        for i in p1:
            all_p1.append(p1[i]); all_p3.append(p3[i])
        for i, r in rep.items():
            all_rep.append({**r, "sample": sid})
        s = d["summary"]
        per_sample[sid] = {
            "n": s["n_questions"], "flagged": s["n_flagged"],
            "written": s["n_written"],
            "base": s["baseline_overall"], "final": s["final_overall"],
            "delta": s["delta_overall"],
            "wp": s.get("write_precision_mean"),
            "wp_stored": s.get("write_precision_stored_mean"),
        }

    n = len(all_p1)
    def mean(xs): return round(sum(xs) / len(xs), 4) if xs else None
    def by_cat(rows):
        out = {}
        for c in CATS:
            v = [r["reward"] for r in rows if r.get("question_type") == c]
            out[c] = mean(v)
        return out

    base = mean([r["reward"] for r in all_p1])
    final = mean([r["reward"] for r in all_p3])
    base_cat = by_cat(all_p1); final_cat = by_cat(all_p3)
    delta_cat = {c: (round(final_cat[c] - base_cat[c], 4)
                     if base_cat[c] is not None and final_cat[c] is not None else None)
                 for c in CATS}

    flagged = sum(v["flagged"] for v in per_sample.values())

    # memoized (written) questions: baseline vs final, correctness flips
    written = [r for r in all_rep if r.get("node_written")]
    # join written -> baseline/final reward by (sample, idx)
    p1map, p3map = {}, {}
    for lp in logs:
        d = json.loads(lp.read_text(encoding="utf-8")); sid = d["meta"]["sample_id"]
        for x in d["pass1"]: p1map[(sid, x["question_idx"])] = x["reward"]
        for x in d["pass3"]: p3map[(sid, x["question_idx"])] = x["reward"]
    w_base = [p1map[(r["sample"], r["question_idx"])] for r in written]
    w_final = [p3map[(r["sample"], r["question_idx"])] for r in written]
    flips_correct = sum(1 for b, f in zip(w_base, w_final) if b < 0.5 <= f)
    now_correct = sum(1 for f in w_final if f >= 0.5)
    now_full = sum(1 for f in w_final if f >= 0.999)

    print("=" * 80)
    print(f"RUN A (GRAFT enabled) -- {len(logs)} samples, {n} questions")
    print("=" * 80)
    print("\n1) ACCURACY WITHOUT GRAFT (baseline/vanilla):")
    print(f"   overall = {base}   ({base*100:.2f}%)")
    print(f"   by cat  = {base_cat}")
    print("\n3) TOTAL ACCURACY WITH GRAFT (final):")
    print(f"   overall = {final}   ({final*100:.2f}%)")
    print(f"   by cat  = {final_cat}")
    print("\n2) IMPROVEMENT DUE TO GRAFT (final - baseline):")
    print(f"   overall = {round(final-base,4):+}   ({(final-base)*100:+.2f} pp)")
    print(f"   by cat  = {delta_cat}")
    print("\n4) HOW MANY QUESTIONS FELL UNDER GRAFT (flagged, suff<tau):")
    print(f"   flagged  = {flagged} / {n}  ({flagged/n*100:.1f}%)")
    print(f"   memoized = {len(written)} (GRAFT wrote an answer)")
    print("\n5) CORRECTLY ANSWERED WITH GRAFT (on the {} memoized questions):".format(len(written)))
    print(f"   baseline mean on these = {mean(w_base)}   final mean = {mean(w_final)}")
    print(f"   flipped WRONG->CORRECT (base<0.5 -> final>=0.5) = {flips_correct}")
    print(f"   now correct (final>=0.5) = {now_correct} / {len(written)}   "
          f"(fully correct final=1.0: {now_full})")

    print("\nPER-SAMPLE:")
    print(f"   {'sample':<9} {'n':>4} {'flag':>4} {'writ':>4} {'base':>7} {'final':>7} {'delta':>7} {'wp':>5} {'wp_st':>5}")
    for sid, v in sorted(per_sample.items()):
        print(f"   {sid:<9} {v['n']:>4} {v['flagged']:>4} {v['written']:>4} "
              f"{v['base']:>7} {v['final']:>7} {v['delta']:>+7} "
              f"{str(v['wp']):>5} {str(v['wp_stored']):>5}")

    out = {
        "n_samples": len(logs), "n_questions": n,
        "baseline_overall": base, "final_overall": final,
        "improvement_overall": round(final - base, 4),
        "baseline_by_cat": base_cat, "final_by_cat": final_cat,
        "improvement_by_cat": delta_cat,
        "flagged": flagged, "memoized": len(written),
        "memoized_baseline_mean": mean(w_base), "memoized_final_mean": mean(w_final),
        "flipped_wrong_to_correct": flips_correct,
        "now_correct": now_correct, "now_fully_correct": now_full,
        "per_sample": per_sample,
    }
    (DATA / "summary_runA_all.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n-> {DATA / 'summary_runA_all.json'}")


if __name__ == "__main__":
    main()
