"""Run B -- GRAFT-disabled A/B ablation over the ORIGINAL vs GRAFT-R-EDITED graph.

Companion to run_graft_react.py (Run A). Run A produces per-conversation EDITED
DBs holding the fact-graftr-* memoized-answer nodes. Here GRAFT is NEVER
triggered (no ReAct, no write-back): we only retrieve + answer, on two graphs --
the pre-GRAFT ORIGINAL and Run A's EDITED graph -- and compare.

Because the ranked retrieval set is DETERMINISTIC given (DB, query) and the
EDITED DB differs from the ORIGINAL ONLY by the added graftr nodes, any change in
a question's retrieved set is 100% attributable to GRAFT. That lets us cleanly
separate:
  * FIRST-CHANCE PICKUP -- do the memoized nodes get retrieved for their own
    question (rank) and lift its answer?
  * REAL REGRESSION vs NOISE -- a reward drop only counts as GRAFT-caused if the
    RETRIEVAL changed AND the ANSWER changed AND a graftr node reached the
    answer-visible top-K; otherwise it is generation/judge noise (which we
    quantify on the byte-identical-retrieval control subset).

Usage:
    python run_graft_react_ablation.py --sample conv-26
    python run_graft_react_ablation.py --sample all
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

_FILE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _FILE_DIR.parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_FILE_DIR))

import run_graft_react as ra  # noqa: E402
from config import (  # noqa: E402
    PPR_BUDGET, PPR_WEIGHT, MAX_MEMORY_WORDS, EVAL_MODEL, MAX_WORKERS,
    CATEGORY_NAMES, DATA_PATH, SAMPLE_IDS,
)

WORK_ROOT = _FILE_DIR / "data" / "graft_react_ablation"
CATS = ["cat1_factual", "cat2_temporal", "cat3_inference", "cat4_detailed"]
ANSWER_VISIBLE_K = 20   # top-K rank proxy for "the answerer could actually see it"


def _norm(s: Optional[str]) -> str:
    return " ".join((s or "").lower().split())


def _mean(xs: List[float]) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


# ---------------------------------------------------------------------------
# Load Run A output: which questions got a memoized node, and its id.
# ---------------------------------------------------------------------------

def _load_runa(runa_dir: Path, sample_id: str) -> Dict[str, Any]:
    log_path = runa_dir / sample_id / "run_log.json"
    if not log_path.exists():
        raise FileNotFoundError(f"Run A log not found: {log_path}")
    data = json.loads(log_path.read_text(encoding="utf-8"))
    written: Dict[int, str] = {}
    for rep in data.get("pass2_repairs", []):
        idx = rep.get("question_idx")
        if idx is not None and rep.get("node_written"):
            written[idx] = rep["node_written"]
    return {"edited_db": Path(data["meta"]["work_db"]), "written": written,
            "runa_summary": data.get("summary", {})}


def _prep_db(src: Path, dst_dir: Path) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    (dst_dir / "blobs").mkdir(parents=True, exist_ok=True)
    work_db = dst_dir / ra.DB_NAME
    s = sqlite3.connect(str(src)); d = sqlite3.connect(str(work_db))
    s.backup(d); s.close(); d.close()
    return work_db


# ---------------------------------------------------------------------------
# Retrieve + answer + judge on ONE graph (graft disabled).
# ---------------------------------------------------------------------------

def _retrieve_answer_judge(retriever, counter, opts, question: str, gold: str
                           ) -> Dict[str, Any]:
    from gaama.services import answer_with_sufficiency
    from locomo_eval import _trim_memory_pack, _compute_hypothesis_reward
    try:
        pack, scored = retriever.retrieve(question, opts)
    except Exception as e:
        return {"error": str(e), "node_ids": [], "answer": "", "reward": 0.0}
    node_ids = [nid for nid, _c, _s in scored if nid]
    pack_t = _trim_memory_pack(pack, MAX_MEMORY_WORDS, budget=PPR_BUDGET)
    answer, suff = answer_with_sufficiency(question, pack_t, llm=counter,
                                           model=EVAL_MODEL, temperature=0)
    judged = _compute_hypothesis_reward(question, gold, answer, counter,
                                        llm_model=EVAL_MODEL, temperature=0)
    return {"node_ids": node_ids, "answer": answer, "sufficiency": suff,
            "reward": judged["reward"]}


def _rank_of(node_ids: List[str], target: str) -> Optional[int]:
    for i, nid in enumerate(node_ids, start=1):
        if nid == target:
            return i
    return None


def _first_graftr_rank(node_ids: List[str]) -> Optional[int]:
    for i, nid in enumerate(node_ids, start=1):
        if str(nid).startswith("fact-graftr-"):
            return i
    return None


# ---------------------------------------------------------------------------
# One sample
# ---------------------------------------------------------------------------

def run(sample_id: str, runa_dir: Path, ppr_w: float, orig_db_shared: Path
        ) -> Dict[str, Any]:
    from gaama.core import QueryFilters
    from locomo_eval import load_dataset
    from concurrent.futures import ThreadPoolExecutor, as_completed

    t0 = time.time()
    runa = _load_runa(runa_dir, sample_id)
    edited_db, written = runa["edited_db"], runa["written"]
    if not edited_db.exists():
        raise FileNotFoundError(f"Edited DB from Run A not found: {edited_db}")

    sdir = WORK_ROOT / sample_id
    edit_db = _prep_db(edited_db, sdir / "edited")   # per-sample edited copy
    orig_graftr = ra._graftr_fact_count(orig_db_shared)
    edit_graftr = ra._graftr_fact_count(edit_db)
    print(f"[{sample_id}] memoized={len(written)}  graftr nodes orig={orig_graftr} "
          f"edited={edit_graftr}", flush=True)

    sdk_orig = ra._make_sdk(orig_db_shared.parent)
    sdk_edit = ra._make_sdk(sdir / "edited")
    counter = ra.CountingLLM(sdk_edit._orchestrator._extractor._llm)
    filters = QueryFilters(agent_id=ra.AGENT_ID, user_id=ra.USER_ID, task_id=sample_id)
    opts = ra._canonical_retrieve_opts(filters, ppr_w)
    ret_orig = sdk_orig._orchestrator._ltm_retriever
    ret_edit = sdk_edit._orchestrator._ltm_retriever

    dataset = load_dataset(DATA_PATH)
    sample = next((it for it in dataset if it.get("sample_id") == sample_id), None)
    if sample is None:
        raise ValueError(f"Sample {sample_id} not in dataset")
    questions = [q for q in sample.get("qa", [])
                 if q.get("category") in CATEGORY_NAMES and q.get("answer")]

    def _one(q_idx: int, qa: Dict[str, Any]) -> Dict[str, Any]:
        question, gold = qa["question"], str(qa.get("answer", ""))
        category = qa.get("category", 0)
        o = _retrieve_answer_judge(ret_orig, counter, opts, question, gold)
        e = _retrieve_answer_judge(ret_edit, counter, opts, question, gold)
        orig_set, edit_set = set(o["node_ids"]), set(e["node_ids"])
        displaced = sorted(orig_set - edit_set)
        graftr_intruders = [n for n in sorted(edit_set - orig_set)
                            if str(n).startswith("fact-graftr-")]
        is_graft = q_idx in written
        memo_id = written.get(q_idx)
        gr_rank = _first_graftr_rank(e["node_ids"])
        return {
            "question_idx": q_idx, "category": category,
            "question_type": CATEGORY_NAMES.get(category, f"cat{category}"),
            "question": question, "gold": gold, "is_graft_question": is_graft,
            "memoized_node_id": memo_id,
            "memoized_rank_edited": _rank_of(e["node_ids"], memo_id) if memo_id else None,
            "first_graftr_rank_edited": gr_rank,
            "graftr_in_answer_visible_topk": bool(gr_rank and gr_rank <= ANSWER_VISIBLE_K),
            "orig_reward": o["reward"], "edit_reward": e["reward"],
            "reward_delta": round(e["reward"] - o["reward"], 4),
            "orig_answer": o["answer"], "edit_answer": e["answer"],
            "answer_identical": _norm(o["answer"]) == _norm(e["answer"]),
            "retrieval_identical_set": orig_set == edit_set,
            "n_orig": len(orig_set),
            "retention": round(len(orig_set & edit_set) / len(orig_set), 4) if orig_set else None,
            "displaced_nodes": displaced,
            "graftr_intruders": graftr_intruders,
        }

    rows: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(questions))) as pool:
        futs = {pool.submit(_one, i, qa): i for i, qa in enumerate(questions)}
        for fut in as_completed(futs):
            try:
                rows.append(fut.result())
            except Exception as ex:
                print(f"  [{sample_id} q{futs[fut]}] ERROR: {ex}", flush=True)
    rows.sort(key=lambda r: r["question_idx"])

    stats = _compute_stats(rows)
    result = {
        "meta": {"sample_id": sample_id, "mode": "graft_disabled_ablation",
                 "generated_at": datetime.now(timezone.utc).isoformat(),
                 "edited_db": str(edited_db), "graftr_nodes_edited": edit_graftr,
                 "answer_visible_k": ANSWER_VISIBLE_K,
                 "elapsed_sec": round(time.time() - t0, 1),
                 "runa_summary": runa["runa_summary"]},
        "stats": stats, "rows": rows,
    }
    (sdir / "run_log_ablation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{sample_id}] done in {result['meta']['elapsed_sec']}s  "
          f"orig={stats['overall']['orig_overall']} edit={stats['overall']['edit_overall']} "
          f"1st-chance={stats['first_chance_pickup']['memoized_retrieval_rate']} "
          f"real_regress={stats['regressions']['n_graft_attributable']}", flush=True)
    return result


# ---------------------------------------------------------------------------
# Per-sample stats
# ---------------------------------------------------------------------------

def _by_cat(rows: List[Dict[str, Any]], field: str) -> Dict[str, Optional[float]]:
    out = {}
    for c in CATS:
        vals = [r[field] for r in rows if r["question_type"] == c]
        out[c] = _mean(vals)
    return out


def _compute_stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    graft = [r for r in rows if r["is_graft_question"]]
    other = [r for r in rows if not r["is_graft_question"]]

    # ---- overall accuracy (graft disabled: passive retrieval of memoized nodes) ----
    overall = {
        "n_questions": len(rows),
        "orig_overall": _mean([r["orig_reward"] for r in rows]),
        "edit_overall": _mean([r["edit_reward"] for r in rows]),
        "orig_by_cat": _by_cat(rows, "orig_reward"),
        "edit_by_cat": _by_cat(rows, "edit_reward"),
    }
    overall["delta_overall"] = round((overall["edit_overall"] or 0)
                                     - (overall["orig_overall"] or 0), 4)

    # ---- (1) first-chance pickup on the memoized (graft) questions ----
    memo_hit = [g for g in graft if g["memoized_rank_edited"] is not None]
    flips_up = [g for g in graft if g["orig_reward"] < 0.5 <= g["edit_reward"]]
    first_chance = {
        "n_graft_questions": len(graft),
        "memoized_node_retrieved": len(memo_hit),
        "memoized_retrieval_rate": round(len(memo_hit) / len(graft), 4) if graft else None,
        "memoized_avg_rank": _mean([g["memoized_rank_edited"] for g in memo_hit]),
        "orig_reward_mean": _mean([g["orig_reward"] for g in graft]),
        "edit_reward_mean": _mean([g["edit_reward"] for g in graft]),
        "reward_lift_mean": _mean([g["reward_delta"] for g in graft]),
        "n_improved": len([g for g in graft if g["reward_delta"] > 1e-9]),
        "n_regressed": len([g for g in graft if g["reward_delta"] < -1e-9]),
        "n_flips_to_correct": len(flips_up),
        "orig_by_cat": _by_cat(graft, "orig_reward"),
        "edit_by_cat": _by_cat(graft, "edit_reward"),
    }

    # ---- (2) REGRESSION analysis on non-graft questions (careful) ----
    # A non-graft reward drop is GRAFT-attributable only if the retrieval changed
    # AND the answer changed AND a graftr node reached the answer-visible top-K.
    # Everything else is generation/judge noise.
    regressed = [r for r in other if r["reward_delta"] < -1e-9]
    def _is_graft_caused(r):
        return (not r["retrieval_identical_set"] and not r["answer_identical"]
                and r["graftr_in_answer_visible_topk"])
    graft_caused = [r for r in regressed if _is_graft_caused(r)]
    noise_regress = [r for r in regressed if not _is_graft_caused(r)]
    regressions = {
        "n_regressed_total": len(regressed),
        "n_graft_attributable": len(graft_caused),   # upper bound (needs tape check)
        "n_noise": len(noise_regress),
        "graft_attributable_detail": [
            {"idx": r["question_idx"], "cat": r["question_type"],
             "orig": r["orig_reward"], "edit": r["edit_reward"],
             "graftr_rank": r["first_graftr_rank_edited"],
             "displaced": r["displaced_nodes"][:5], "q": r["question"][:70]}
            for r in graft_caused],
    }

    # ---- (3) generation-noise vs judge-noise (byte-identical-retrieval control) ----
    # On identical retrieval the memory INPUT is byte-identical, so any answer or
    # reward difference is model/judge nondeterminism (temperature 0), NOT the edit.
    ident = [r for r in other if r["retrieval_identical_set"]]
    ident_ans_same = [r for r in ident if r["answer_identical"]]
    gen_noise = [r for r in ident if not r["answer_identical"]]
    judge_noise = [r for r in ident_ans_same if abs(r["reward_delta"]) > 1e-9]
    noise = {
        "control_n_identical_retrieval": len(ident),
        "generation_noise_n": len(gen_noise),
        "generation_noise_rate": round(len(gen_noise) / len(ident), 4) if ident else None,
        "judge_noise_n": len(judge_noise),
        "judge_noise_rate_given_same_answer": (
            round(len(judge_noise) / len(ident_ans_same), 4) if ident_ans_same else None),
        "mean_abs_reward_delta_identical": _mean([abs(r["reward_delta"]) for r in ident]),
        "mean_abs_reward_delta_pure_judge": _mean([abs(r["reward_delta"]) for r in ident_ans_same]),
    }

    # ---- displacement footprint (deterministic) ----
    displacement = {
        "n_other": len(other),
        "n_retrieval_identical": len(ident),
        "n_retrieval_changed": len(other) - len(ident),
        "mean_retention": _mean([r["retention"] for r in other]),
        "n_graftr_in_answer_visible_topk": len([r for r in other if r["graftr_in_answer_visible_topk"]]),
    }
    return {"overall": overall, "first_chance_pickup": first_chance,
            "regressions": regressions, "noise": noise, "displacement": displacement}


# ---------------------------------------------------------------------------
# Cross-sample aggregation (micro-average over all questions)
# ---------------------------------------------------------------------------

def _aggregate(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    ok = [r for r in results if not r.get("error")]
    allrows = [row for r in ok for row in r["rows"]]
    graft = [r for r in allrows if r["is_graft_question"]]
    other = [r for r in allrows if not r["is_graft_question"]]
    combined = _compute_stats(allrows)  # recompute on the pooled rows = micro-average
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_samples": len(ok), "n_questions": len(allrows),
        "n_graft_questions": len(graft), "n_other_questions": len(other),
        **combined,
        "per_sample": {r["meta"]["sample_id"]: {
            "orig": r["stats"]["overall"]["orig_overall"],
            "edit": r["stats"]["overall"]["edit_overall"],
            "delta": r["stats"]["overall"]["delta_overall"],
            "n_graft": r["stats"]["first_chance_pickup"]["n_graft_questions"],
            "memo_rate": r["stats"]["first_chance_pickup"]["memoized_retrieval_rate"],
            "real_regress": r["stats"]["regressions"]["n_graft_attributable"],
        } for r in ok},
    }


def _print_agg(agg: Dict[str, Any]) -> None:
    o, g = agg["overall"], agg["first_chance_pickup"]
    reg, nz = agg["regressions"], agg["noise"]
    print("\n" + "=" * 78)
    print(f"RUN B AGGREGATE (graft disabled) -- {agg['n_samples']} samples, "
          f"{agg['n_questions']} questions")
    print("-" * 78)
    print(f"TOTAL ACCURACY   orig={o['orig_overall']}  edited={o['edit_overall']}  "
          f"delta={o['delta_overall']:+}")
    print(f"  by cat orig : {o['orig_by_cat']}")
    print(f"  by cat edit : {o['edit_by_cat']}")
    print(f"\n(1) FIRST-CHANCE PICKUP (graft questions, n={g['n_graft_questions']}):")
    print(f"    memoized node retrieved : {g['memoized_node_retrieved']}/{g['n_graft_questions']} "
          f"(rate={g['memoized_retrieval_rate']}, avg_rank={g['memoized_avg_rank']})")
    print(f"    reward {g['orig_reward_mean']} -> {g['edit_reward_mean']} (lift {g['reward_lift_mean']:+}), "
          f"flips_to_correct={g['n_flips_to_correct']}, regressed={g['n_regressed']}")
    print(f"\n(2) REGRESSIONS (non-graft, n_regressed={reg['n_regressed_total']}):")
    print(f"    GRAFT-attributable (upper bound) : {reg['n_graft_attributable']}")
    print(f"    noise                            : {reg['n_noise']}")
    print(f"\n(3) NOISE FLOOR (byte-identical-retrieval control, n={nz['control_n_identical_retrieval']}):")
    print(f"    generation noise : {nz['generation_noise_n']} answers changed "
          f"(rate={nz['generation_noise_rate']})")
    print(f"    judge noise      : {nz['judge_noise_n']} scores changed on identical answers "
          f"(rate={nz['judge_noise_rate_given_same_answer']})")
    print(f"    mean|dReward| identical-retrieval = {nz['mean_abs_reward_delta_identical']} "
          f"(pure judge = {nz['mean_abs_reward_delta_pure_judge']})")
    print("=" * 78)


def main() -> None:
    ap = argparse.ArgumentParser(description="GRAFT-disabled A/B ablation (Run B).")
    ap.add_argument("--sample", type=str, nargs="+", default=["conv-26"])
    ap.add_argument("--runa-dir", type=str, default=str(ra.WORK_ROOT))
    ap.add_argument("--ppr", type=float, default=PPR_WEIGHT)
    args = ap.parse_args()
    samples = SAMPLE_IDS if args.sample == ["all"] else args.sample
    runa_dir = Path(args.runa_dir)

    # Shared read-only ORIGINAL graph copy (identical across samples).
    print(f"Prepping shared ORIGINAL graph copy ...", flush=True)
    orig_db = _prep_db(ra.DEFAULT_SOURCE_DB, WORK_ROOT / "_orig_shared")

    results = []
    for sid in samples:
        try:
            results.append(run(sid, runa_dir, args.ppr, orig_db))
        except Exception as ex:
            import traceback
            print(f"[{sid}] FAILED: {ex}", flush=True)
            results.append({"meta": {"sample_id": sid}, "error": str(ex),
                            "traceback": traceback.format_exc()})

    if len([r for r in results if not r.get("error")]) >= 1:
        agg = _aggregate(results)
        (WORK_ROOT / "run_log_ablation_all.json").write_text(
            json.dumps(agg, ensure_ascii=False, indent=2), encoding="utf-8")
        _print_agg(agg)
        print(f"\naggregate -> {WORK_ROOT / 'run_log_ablation_all.json'}")


if __name__ == "__main__":
    main()
