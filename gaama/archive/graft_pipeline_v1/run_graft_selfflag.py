"""Improved GRAFT (self-flag + creation-time temporal guard) for LoCoMo.

Implements the plan in paper/gaama-paper/review_response/graft_improvement_plan.md:

  Change 1 -- fold sufficiency triage into the main answer call (no separate
              triage agent). Three-pass run:
                Pass 1: answer + self-flag (one LLM call/question)
                Pass 2: FULL deep repair on flagged questions only (pre_flagged)
                Pass 3: re-evaluate ALL questions on the repaired graph
  Change 2 -- temporal fix strictly at fact-creation time
              (block_single_event_dated_facts).

The work DB is a fresh COPY of the original GAAMA run DB (without GRAFT); the
original is never modified. Everything is written to a structured JSON log.

Usage:
    python run_graft_selfflag.py --sample conv-26
    python run_graft_selfflag.py --sample conv-26 --tau 0.7
    python run_graft_selfflag.py --sample conv-26 --source-db <path-to-pre-graft.sqlite>
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sqlite3
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

# ---------------------------------------------------------------------------
# Path setup (mirror run_graft.py)
# ---------------------------------------------------------------------------
_FILE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _FILE_DIR.parent.parent.parent  # gaama/evals/locomo -> repo root
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_FILE_DIR))

from config import (  # noqa: E402
    PPR_BUDGET, PPR_WEIGHT, PPR_SIM_WEIGHT, PPR_EXPANSION_DEPTH,
    MAX_MEMORY_WORDS, LLM_MODEL, EVAL_MODEL, EMBEDDING_MODEL, MAX_WORKERS,
    CATEGORY_NAMES, DATA_PATH, SAMPLE_IDS,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
AGENT_ID = "agent-locomo"
USER_ID = "locomo"
DB_NAME = "locomo_memory.sqlite"

# Original GAAMA run DB WITHOUT graft (pre-edit concept graph, all 10 convs).
DEFAULT_SOURCE_DB = _REPO_ROOT / "evals" / "locomo_sdk" / "data" / "locomo_memory_concept_graph.sqlite"
# New work area (never touches the original).
WORK_ROOT = _FILE_DIR / "data" / "graft_selfflag"

# GRAFT deep-repair sub-retrieval budget (same as run_graft.py).
GRAFT_SUB_BUDGET_FACTS = 5
GRAFT_SUB_BUDGET_EPISODES = 10
GRAFT_SUB_MAX_MEMORY_WORDS = 600
GRAFT_FACT_BELIEF = 0.85
GRAFT_MAX_FACTS_PER_QUERY = 2
GRAFT_MAX_ANALYSIS_QUESTIONS = 3

DEFAULT_TAU = 0.7  # sufficiency threshold: flag for repair when suff < tau


# ---------------------------------------------------------------------------
# Token counting
# ---------------------------------------------------------------------------
try:
    import tiktoken
    try:
        _ENC = tiktoken.encoding_for_model("gpt-4o-mini")
    except Exception:
        _ENC = tiktoken.get_encoding("o200k_base")
    def _ntok(s: str) -> int:
        return len(_ENC.encode(s or ""))
except Exception:  # tiktoken missing -> rough fallback
    def _ntok(s: str) -> int:
        return max(1, len(s or "") // 4)


def _classify_prompt(prompt: str) -> str:
    """Tag an LLM call by scanning the prompt for known markers."""
    p = prompt or ""
    if "GRAFT Sufficiency Judge" in p:
        return "graft_triage"          # MUST be 0 in the self-flag design
    if "Answer from memory (with sufficiency)" in p:
        return "answer_flag"           # Pass 1 / Pass 3 answer + flag
    if "fraction of the reference answer" in p:
        return "eval_judge"            # reward judge (eval only, vs gold)
    if "Chain-of-Thought Reasoning and Edit Planning" in p:
        return "graft_reason_and_plan"
    if "analysis questions" in p.lower() and "graph" in p.lower():
        return "graft_decompose"
    if "proposed_edits" in p or ("verify" in p.lower() and "edit" in p.lower()):
        return "graft_verify"
    # fall back to first markdown header
    for line in p.splitlines():
        line = line.strip()
        if line.startswith("#"):
            return "hdr:" + line.lstrip("# ").strip()[:48]
    return "other"


class CountingLLM:
    """Transparent proxy around an LLM adapter that records every complete()."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._lock = threading.Lock()
        self.calls: List[Dict[str, Any]] = []

    def complete(self, prompt: str, **kwargs: Any) -> str:
        resp = self._inner.complete(prompt, **kwargs)
        tag = _classify_prompt(prompt)
        rec = {
            "tag": tag,
            "prompt_tokens": _ntok(prompt),
            "resp_tokens": _ntok(resp or ""),
        }
        with self._lock:
            self.calls.append(rec)
        return resp

    def __getattr__(self, name: str) -> Any:  # delegate everything else
        return getattr(self._inner, name)

    # --- reporting ---
    def breakdown(self) -> Dict[str, Any]:
        by_tag: Dict[str, Dict[str, int]] = {}
        for c in self.calls:
            t = by_tag.setdefault(c["tag"], {"count": 0, "prompt_tokens": 0, "resp_tokens": 0})
            t["count"] += 1
            t["prompt_tokens"] += c["prompt_tokens"]
            t["resp_tokens"] += c["resp_tokens"]
        total_calls = len(self.calls)
        total_tokens = sum(c["prompt_tokens"] + c["resp_tokens"] for c in self.calls)
        return {
            "by_tag": by_tag,
            "triage_calls": by_tag.get("graft_triage", {}).get("count", 0),
            "total_calls": total_calls,
            "total_tokens": total_tokens,
        }

    def snapshot(self) -> int:
        with self._lock:
            return len(self.calls)


# ---------------------------------------------------------------------------
# Capture graph_repairer INFO logs (edit rejections, incl. the temporal guard)
# ---------------------------------------------------------------------------
class ListLogHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.records: List[str] = []
        self._lock = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = record.getMessage()
        except Exception:
            return
        with self._lock:
            self.records.append(msg)


# ---------------------------------------------------------------------------
# SDK factory (mirror run_graft.py)
# ---------------------------------------------------------------------------

def _make_sdk(data_dir: Path):
    from gaama.api import create_default_sdk
    from gaama.config.settings import (
        SDKSettings, StorageSettings, LLMSettings, EmbeddingSettings,
    )
    settings = SDKSettings(
        storage=StorageSettings(
            sqlite_path=data_dir / DB_NAME,
            blob_root=data_dir / "blobs",
        ),
        llm=LLMSettings(
            provider="openai", model=LLM_MODEL,
            api_key_env="OPENAI_API_KEY", max_tokens=16000,
        ),
        embedding=EmbeddingSettings(
            model=EMBEDDING_MODEL, api_key_env="OPENAI_API_KEY",
        ),
    )
    return create_default_sdk(settings, agent_id=AGENT_ID)


def _graft_fact_count(db_path: Path) -> int:
    """Count GRAFT-inserted fact nodes (node_id LIKE 'fact-graft-%')."""
    if not db_path.exists():
        return 0
    con = sqlite3.connect(str(db_path))
    try:
        cur = con.cursor()
        cur.execute("SELECT count(*) FROM nodes WHERE node_id LIKE 'fact-graft-%'")
        return cur.fetchone()[0]
    except Exception:
        return 0
    finally:
        con.close()


def _node_count(db_path: Path) -> int:
    con = sqlite3.connect(str(db_path))
    try:
        cur = con.cursor()
        cur.execute("SELECT count(*) FROM nodes")
        return cur.fetchone()[0]
    except Exception:
        return -1
    finally:
        con.close()


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(sample_id: str, source_db: Path, tau: float, ppr_w: float) -> Dict[str, Any]:
    from gaama.core import QueryFilters, Scope, RetrievalBudget
    from gaama.core.types import GRAFTConfig
    from gaama.services.interfaces import RetrieveOptions
    from gaama.services.graph_repairer import GraphRepairer
    from gaama.services import answer_with_sufficiency
    from locomo_eval import (
        load_dataset, _trim_memory_pack, _compute_hypothesis_reward,
        evaluate_sample, save_results_jsonl, compute_summary,
    )
    from concurrent.futures import ThreadPoolExecutor, as_completed

    t_start = time.time()
    sdir = WORK_ROOT / sample_id
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "blobs").mkdir(parents=True, exist_ok=True)
    work_db = sdir / DB_NAME

    # ---- 0. Copy the original pre-GRAFT DB to the new work DB ----
    print(f"[{sample_id}] Copying pre-GRAFT DB -> {work_db}", flush=True)
    if not source_db.exists():
        raise FileNotFoundError(f"Source DB not found: {source_db}")
    src = sqlite3.connect(str(source_db))
    dst = sqlite3.connect(str(work_db))
    src.backup(dst)
    src.close(); dst.close()
    nodes_before = _node_count(work_db)
    graft_before = _graft_fact_count(work_db)
    print(f"[{sample_id}] work DB nodes={nodes_before}, pre-existing graft facts={graft_before}", flush=True)

    # ---- capture graph_repairer edit logs (incl. temporal-guard rejections) ----
    gr_logger = logging.getLogger("gaama.services.graph_repairer")
    gr_logger.setLevel(logging.INFO)
    log_handler = ListLogHandler()
    gr_logger.addHandler(log_handler)

    # ---- load questions ----
    dataset = load_dataset(DATA_PATH)
    sample = next((it for it in dataset if it.get("sample_id") == sample_id), None)
    if sample is None:
        raise ValueError(f"Sample {sample_id} not in dataset")
    questions = [q for q in sample.get("qa", [])
                 if q.get("category") in CATEGORY_NAMES and q.get("answer")]
    print(f"[{sample_id}] {len(questions)} questions", flush=True)

    filters = QueryFilters(agent_id=AGENT_ID, user_id=USER_ID, task_id=sample_id)
    scope = Scope(agent_id=AGENT_ID, user_id=USER_ID, task_id=sample_id)

    # =====================================================================
    # PASS 1 -- answer + self-flag (one LLM call/question) + baseline judge
    # =====================================================================
    # Shared evaluator: retrieve + answer_with_sufficiency + judge-vs-gold.
    # Used for BOTH the baseline (pre-GRAFT) and the final (post-GRAFT) passes,
    # so the ONLY difference between them is the graph (the GRAFT edits) -- the
    # answer path is identical, removing any answer-prompt confound.
    def _eval_one(sdk_, counter_, q_idx: int, qa: Dict[str, Any]) -> Dict[str, Any]:
        question = qa["question"]
        gt = str(qa.get("answer", ""))
        category = qa.get("category", 0)
        pack = sdk_.retrieve(
            question, filters=filters, budget=PPR_BUDGET, sources="ltm",
            ppr_score_weight=ppr_w, sim_score_weight=PPR_SIM_WEIGHT,
            semantic_only=False, expansion_depth=PPR_EXPANSION_DEPTH,
            max_memory_words=MAX_MEMORY_WORDS,
        )
        pack = _trim_memory_pack(pack, MAX_MEMORY_WORDS, budget=PPR_BUDGET)
        retrieved_text = pack.to_text(include_citations=False).strip()
        answer, suff = answer_with_sufficiency(
            question, pack, llm=counter_, model=EVAL_MODEL, temperature=0,
        )
        judged = _compute_hypothesis_reward(question, gt, answer, counter_,
                                            llm_model=EVAL_MODEL, temperature=0)
        return {
            "question_idx": q_idx, "category": category,
            "question_type": CATEGORY_NAMES.get(category, f"cat{category}"),
            "question": question, "answer": gt, "hypothesis": answer,
            "sufficiency": suff, "flagged": bool(suff < tau),
            "reward": judged["reward"], "justification": judged["justification"],
            "retrieved_words": len(retrieved_text.split()),
        }

    def _eval_all(sdk_, counter_) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        workers = min(MAX_WORKERS, len(questions))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_eval_one, sdk_, counter_, i, qa): i
                    for i, qa in enumerate(questions)}
            for fut in as_completed(futs):
                try:
                    rows.append(fut.result())
                except Exception as e:
                    print(f"  [eval {futs[fut]}] ERROR: {e}", flush=True)
        rows.sort(key=lambda r: r["question_idx"])
        return rows

    print(f"[{sample_id}] PASS 1: answer + self-flag ...", flush=True)
    sdk = _make_sdk(sdir)
    counter = CountingLLM(sdk._orchestrator._extractor._llm)
    sdk._orchestrator._extractor._llm = counter

    pass1 = _eval_all(sdk, counter)
    flagged = [r for r in pass1 if r["flagged"]]
    base_overall = sum(r["reward"] for r in pass1) / len(pass1) if pass1 else 0.0
    print(f"[{sample_id}] PASS 1 done: baseline reward={base_overall:.4f}, "
          f"flagged={len(flagged)}/{len(pass1)} (tau={tau})", flush=True)

    # =====================================================================
    # PASS 2 -- FULL deep repair on flagged questions only (pre_flagged=True)
    # =====================================================================
    print(f"[{sample_id}] PASS 2: full deep repair on {len(flagged)} flagged ...", flush=True)
    orch = sdk._orchestrator
    graft_config = GRAFTConfig(
        enabled=True,
        use_answer_flag=True,                    # Change 1: skip internal triage
        block_single_event_dated_facts=True,     # Change 2: creation-time temporal guard
        reward_threshold=tau,
        max_analysis_questions=GRAFT_MAX_ANALYSIS_QUESTIONS,
        max_edits_per_query=4,
        verify_edits_before_insert=True,
        graft_fact_belief=GRAFT_FACT_BELIEF,
        max_facts_per_query=GRAFT_MAX_FACTS_PER_QUERY,
        max_concepts_per_query=2,
    )
    graft = GraphRepairer(
        node_store=orch._node_store, graph_store=orch._graph_store,
        vector_store=orch._vector_store, embedder=orch._embedder,
        llm=counter, retriever=orch._ltm_retriever, config=graft_config,
    )
    sub_opts = RetrieveOptions(
        filters=filters,
        budget=RetrievalBudget(max_facts=GRAFT_SUB_BUDGET_FACTS, max_reflections=0,
                               max_skills=0, max_episodes=GRAFT_SUB_BUDGET_EPISODES),
        sources="ltm", semantic_only=False,
        ppr_score_weight=ppr_w, sim_score_weight=PPR_SIM_WEIGHT,
        expansion_depth=PPR_EXPANSION_DEPTH, max_memory_words=GRAFT_SUB_MAX_MEMORY_WORDS,
    )

    pass2_repairs: List[Dict[str, Any]] = []
    facts_added = concepts_added = 0
    # Deep repair mutates the DB -> run serially to avoid SQLite write races.
    for r in flagged:
        question = r["question"]
        try:
            pack, scored_items = orch._ltm_retriever.retrieve(question, sub_opts)
            report = graft.learn_from_failure(
                query=question, ground_truth=None, hypothesis=r["hypothesis"],
                reward_before=0.0, memory_pack=pack, scored_items=scored_items,
                scope=scope, filters=filters, retrieve_options=sub_opts,
                pre_flagged=True,      # <- NEVER calls _judge_retrieval
            )
            nf = sum(1 for op in report.edit_ops if op.op_type == "CREATE_FACT")
            nc = sum(1 for op in report.edit_ops if op.op_type == "CREATE_CONCEPT")
            facts_added += nf
            concepts_added += nc
            pass2_repairs.append({
                "question_idx": r["question_idx"], "question": question,
                "category": r["category"], "sufficiency": r["sufficiency"],
                "analysis_questions_generated": report.analysis_questions_generated,
                "edits_planned": report.edits_planned,
                "edits_executed": report.edits_executed,
                "edits_skipped": report.edits_skipped,
                "edit_ops": [
                    {"op_type": op.op_type,
                     "fact_text": op.params.get("fact_text"),
                     "concept_label": op.params.get("concept_label"),
                     "belief": op.params.get("belief"),
                     "source_episode_ids": op.params.get("source_episode_ids"),
                     "concepts": op.params.get("concepts"),
                     "root_cause": op.root_cause}
                    for op in report.edit_ops
                ],
                "chain_of_thought": report.chain_of_thought,
            })
            if report.edits_executed:
                print(f"  [repair {r['question_idx']}] +{nf}F +{nc}C  {question[:50]}", flush=True)
        except Exception as e:
            print(f"  [repair {r['question_idx']}] ERROR: {e}", flush=True)
            pass2_repairs.append({"question_idx": r["question_idx"],
                                  "question": question, "error": str(e)})

    graft_after = _graft_fact_count(work_db)
    print(f"[{sample_id}] PASS 2 done: +{facts_added} facts +{concepts_added} concepts; "
          f"graft facts in DB now {graft_after}", flush=True)

    # =====================================================================
    # PASS 3 -- re-evaluate ALL questions on the repaired graph (fresh SDK)
    # =====================================================================
    print(f"[{sample_id}] PASS 3: re-evaluate all questions (same answer path) ...", flush=True)
    sdk2 = _make_sdk(sdir)
    counter2 = CountingLLM(sdk2._orchestrator._extractor._llm)
    sdk2._orchestrator._extractor._llm = counter2
    final = _eval_all(sdk2, counter2)
    final_overall = sum(r["reward"] for r in final) / len(final) if final else 0.0
    print(f"[{sample_id}] PASS 3 done: final reward={final_overall:.4f}", flush=True)

    gr_logger.removeHandler(log_handler)

    # ---- per-category summaries ----
    def _by_cat(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
        out: Dict[str, List[float]] = {}
        for r in rows:
            out.setdefault(r.get("question_type", "?"), []).append(float(r["reward"]))
        return {k: {"avg_reward": sum(v) / len(v), "n": len(v)} for k, v in sorted(out.items())}

    base_by_cat = _by_cat(pass1)
    final_by_cat = _by_cat(final)
    delta_by_cat = {
        k: round(final_by_cat.get(k, {}).get("avg_reward", 0.0)
                 - base_by_cat.get(k, {}).get("avg_reward", 0.0), 4)
        for k in sorted(set(base_by_cat) | set(final_by_cat))
    }

    guard_rejections = [m for m in log_handler.records if "temporal guard" in m]

    calls1 = counter.breakdown()
    calls3 = counter2.breakdown()

    result = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "sample_id": sample_id,
            "source_db": str(source_db),
            "work_db": str(work_db),
            "tau": tau, "ppr_weight": ppr_w, "sim_weight": PPR_SIM_WEIGHT,
            "expansion_depth": PPR_EXPANSION_DEPTH,
            "max_memory_words": MAX_MEMORY_WORDS,
            "budget": {"facts": PPR_BUDGET.max_facts, "reflections": PPR_BUDGET.max_reflections,
                       "skills": PPR_BUDGET.max_skills, "episodes": PPR_BUDGET.max_episodes},
            "llm_model": LLM_MODEL, "eval_model": EVAL_MODEL,
            "graft_config": {"use_answer_flag": True, "block_single_event_dated_facts": True,
                             "graft_fact_belief": GRAFT_FACT_BELIEF,
                             "max_facts_per_query": GRAFT_MAX_FACTS_PER_QUERY,
                             "max_analysis_questions": GRAFT_MAX_ANALYSIS_QUESTIONS},
            "elapsed_sec": round(time.time() - t_start, 1),
        },
        "db_stats": {
            "nodes_before": nodes_before, "graft_facts_before": graft_before,
            "graft_facts_after": graft_after, "graft_facts_added_in_db": graft_after - graft_before,
        },
        "summary": {
            "n_questions": len(pass1),
            "n_flagged": len(flagged),
            "flag_rate": round(len(flagged) / len(pass1), 4) if pass1 else 0.0,
            "baseline_overall": round(base_overall, 4),
            "final_overall": round(final_overall, 4),
            "delta_overall": round(final_overall - base_overall, 4),
            "baseline_by_category": base_by_cat,
            "final_by_category": final_by_cat,
            "delta_by_category": delta_by_cat,
            "facts_proposed": facts_added, "concepts_proposed": concepts_added,
            "temporal_guard_rejections": len(guard_rejections),
        },
        "llm_calls": {
            "pass1_and_pass2": calls1,     # Pass 1 answer+flag+judge and Pass 2 deep repair share `counter`
            "pass3": calls3,
            "triage_calls_total": calls1["triage_calls"] + calls3["triage_calls"],
            "note": "triage_calls_total MUST be 0 -- sufficiency comes from the answer_flag call",
        },
        "temporal_guard_rejection_msgs": guard_rejections,
        "graph_repairer_log": log_handler.records,
        "pass1": pass1,
        "pass2_repairs": pass2_repairs,
        "pass3": [
            {"question_idx": r.get("question_idx"), "category": r.get("category"),
             "question_type": r.get("question_type"), "question": r.get("question"),
             "hypothesis": r.get("hypothesis"), "reward": r.get("reward"),
             "justification": r.get("justification")}
            for r in sorted(final, key=lambda x: x.get("question_idx", 0))
        ],
    }

    # ---- write JSON logs ----
    log_path = sdir / "run_log.json"
    log_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{sample_id}] JSON log -> {log_path}", flush=True)
    # also per-pass JSONL for compatibility with existing tooling
    save_results_jsonl(
        [{**r, "sample_id": sample_id} for r in pass1],
        sdir / "pass1_baseline.jsonl",
    )
    save_results_jsonl([{**r, "sample_id": sample_id} for r in final],
                       sdir / "pass3_final.jsonl")

    return result


def _run_one_safe(args_tuple) -> Dict[str, Any]:
    """Top-level worker for multiprocessing: run one sample, never raise."""
    sample_id, source_db, tau, ppr = args_tuple
    try:
        return run(sample_id, Path(source_db), tau, ppr)
    except Exception as e:  # keep the pool alive; record the failure
        import traceback
        return {"meta": {"sample_id": sample_id}, "error": str(e),
                "traceback": traceback.format_exc()}


def _print_result(res: Dict[str, Any]) -> None:
    if res.get("error"):
        print(f"  {res['meta'].get('sample_id','?'):<10} ERROR: {res['error']}", flush=True)
        return
    s = res["summary"]; lc = res["llm_calls"]
    print(f"  {res['meta']['sample_id']:<10} n={s['n_questions']:>4} "
          f"flag={s['n_flagged']:>3}({s['flag_rate']*100:4.1f}%) "
          f"base={s['baseline_overall']:.4f} final={s['final_overall']:.4f} "
          f"d={s['delta_overall']:+.4f} +{s['facts_proposed']}F "
          f"guard={s['temporal_guard_rejections']} triage={lc['triage_calls_total']}", flush=True)


def _aggregate(results: List[Dict[str, Any]], tau: float, ppr: float) -> Dict[str, Any]:
    """Micro-average across samples (weighted by question count)."""
    ok = [r for r in results if not r.get("error")]
    cats = ["cat1_factual", "cat2_temporal", "cat3_inference", "cat4_detailed"]

    def _micro(field: str) -> float:
        num = sum(r["summary"][field] * r["summary"]["n_questions"] for r in ok)
        den = sum(r["summary"]["n_questions"] for r in ok)
        return round(num / den, 4) if den else 0.0

    def _micro_cat(which: str) -> Dict[str, float]:
        out = {}
        for c in cats:
            num = den = 0.0
            for r in ok:
                cell = r["summary"][which].get(c)
                if cell:
                    num += cell["avg_reward"] * cell["n"]; den += cell["n"]
            out[c] = round(num / den, 4) if den else None
        return out

    base_cat = _micro_cat("baseline_by_category")
    final_cat = _micro_cat("final_by_category")
    delta_cat = {c: (round(final_cat[c] - base_cat[c], 4)
                     if base_cat[c] is not None and final_cat[c] is not None else None)
                 for c in cats}
    total_triage = sum(r["llm_calls"]["triage_calls_total"] for r in ok)
    total_tokens = sum(r["llm_calls"]["pass1_and_pass2"]["total_tokens"]
                       + r["llm_calls"]["pass3"]["total_tokens"] for r in ok)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tau": tau, "ppr_weight": ppr,
        "n_samples_ok": len(ok), "n_samples_failed": len(results) - len(ok),
        "total_questions": sum(r["summary"]["n_questions"] for r in ok),
        "total_flagged": sum(r["summary"]["n_flagged"] for r in ok),
        "overall_baseline": _micro("baseline_overall"),
        "overall_final": _micro("final_overall"),
        "overall_delta": round(_micro("final_overall") - _micro("baseline_overall"), 4),
        "baseline_by_category": base_cat,
        "final_by_category": final_cat,
        "delta_by_category": delta_cat,
        "total_facts_proposed": sum(r["summary"]["facts_proposed"] for r in ok),
        "total_facts_in_db": sum(r["db_stats"]["graft_facts_added_in_db"] for r in ok),
        "total_temporal_guard_blocks": sum(r["summary"]["temporal_guard_rejections"] for r in ok),
        "triage_calls_total": total_triage,
        "total_llm_tokens": total_tokens,
        "per_sample": {r["meta"]["sample_id"]: r["summary"] for r in ok},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Improved GRAFT (self-flag) on LoCoMo.")
    ap.add_argument("--sample", type=str, nargs="+", default=["conv-26"],
                    help="Sample id(s), or 'all' for all 10 in parallel.")
    ap.add_argument("--tau", type=float, default=DEFAULT_TAU)
    ap.add_argument("--ppr", type=float, default=PPR_WEIGHT)
    ap.add_argument("--procs", type=int, default=5, help="Parallel sample processes for 'all'.")
    ap.add_argument("--source-db", type=str, default=str(DEFAULT_SOURCE_DB))
    args = ap.parse_args()

    samples = SAMPLE_IDS if args.sample == ["all"] else args.sample

    print("=" * 74)
    print(f"Improved GRAFT (self-flag) -- {len(samples)} sample(s)  tau={args.tau} ppr={args.ppr}")
    print(f"  samples: {', '.join(samples)}")
    print(f"  source (pre-GRAFT) DB: {args.source_db}")
    print("=" * 74)

    t0 = time.time()
    work = [(sid, args.source_db, args.tau, args.ppr) for sid in samples]
    if len(samples) == 1:
        results = [_run_one_safe(work[0])]
    else:
        import multiprocessing
        with multiprocessing.Pool(processes=min(args.procs, len(samples))) as pool:
            results = pool.map(_run_one_safe, work)
    elapsed = time.time() - t0

    print("\n" + "=" * 74)
    print(f"PER-SAMPLE RESULTS ({elapsed:.0f}s)")
    print("-" * 74)
    for res in sorted(results, key=lambda r: r["meta"].get("sample_id", "")):
        _print_result(res)

    if len([r for r in results if not r.get("error")]) > 1:
        agg = _aggregate(results, args.tau, args.ppr)
        agg_path = WORK_ROOT / "run_log_all.json"
        agg_path.write_text(json.dumps(agg, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n" + "=" * 74)
        print(f"AGGREGATE (micro-avg over {agg['n_samples_ok']} samples, "
              f"{agg['total_questions']} questions)")
        print("-" * 74)
        print(f"  overall baseline : {agg['overall_baseline']:.4f}")
        print(f"  overall final    : {agg['overall_final']:.4f}   (delta {agg['overall_delta']:+.4f})")
        print(f"  by-cat baseline  : {agg['baseline_by_category']}")
        print(f"  by-cat final     : {agg['final_by_category']}")
        print(f"  by-cat delta     : {agg['delta_by_category']}")
        print(f"  flagged total    : {agg['total_flagged']} / {agg['total_questions']}")
        print(f"  facts (prop/inDB): {agg['total_facts_proposed']} / {agg['total_facts_in_db']}")
        print(f"  temporal blocks  : {agg['total_temporal_guard_blocks']}")
        print(f"  TRIAGE CALLS     : {agg['triage_calls_total']}   (target 0)")
        print(f"  total LLM tokens : {agg['total_llm_tokens']:,}")
        print(f"  aggregate log    : {agg_path}")
        print("=" * 74)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
