"""GRAFT-R (ReAct answer-solving + memoization) on LoCoMo.

Mirrors run_graft_selfflag.py's 3-pass, DB-copy-isolated harness, but Pass 2
replaces the fixed decompose/plan pipeline with the ReAct solver
(ReActGraphRepairer.solve_and_writeback): a hard-bounded ReAct loop that probes
memory from different angles until it can answer, then memoizes ONLY the derived
answer as one fact-graftr-* node wired to its source episode(s) and concept(s).

  Pass 1: answer + self-flag (one LLM call/question) + baseline judge-vs-gold.
  Pass 2: ReAct solve+memoize on flagged questions only (pre_flagged=True).
  Pass 3: re-evaluate ALL questions on the repaired graph (same answer path).
  Optional: --paraphrase K -> probe whether memoized answers are retrieved by
            K paraphrases of each solved question (the memoization value-prop).

The work DB is a fresh COPY of the pre-GRAFT GAAMA run DB; the original is never
modified. Everything is written to a structured JSON log.

Usage:
    python run_graft_react.py --sample conv-26
    python run_graft_react.py --sample conv-26 --tau 0.7 --max-iters 5 --paraphrase 2
    python run_graft_react.py --sample all --procs 5
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import sqlite3
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

# ---------------------------------------------------------------------------
# Path setup (mirror run_graft_selfflag.py)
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
    LLM_PROVIDER, EMBEDDING_PROVIDER,
)

# Library progress (graph construction, retries) is emitted via logging.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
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
WORK_ROOT = _FILE_DIR / "data" / "graft_react"

# ReAct sub-retrieval budget (used inside the loop's search_memory tool).
GRAFT_SUB_BUDGET_FACTS = 5
GRAFT_SUB_BUDGET_EPISODES = 10
GRAFT_SUB_MAX_MEMORY_WORDS = 600
DERIVED_ANSWER_BELIEF = 0.80

DEFAULT_TAU = 0.7           # flag for repair when self-rated sufficiency < tau
DEFAULT_MAX_ITERS = 5       # HARD cap on ReAct loop turns
DEFAULT_MAX_SEARCHES = 6    # cap on search_memory actions per question


# ---------------------------------------------------------------------------
# Token counting (identical to run_graft_selfflag.py)
# ---------------------------------------------------------------------------
try:
    import tiktoken
    try:
        _ENC = tiktoken.encoding_for_model("gpt-4o-mini")
    except Exception:
        _ENC = tiktoken.get_encoding("o200k_base")
    def _ntok(s: str) -> int:
        return len(_ENC.encode(s or ""))
except Exception:
    def _ntok(s: str) -> int:
        return max(1, len(s or "") // 4)


def _classify_prompt(prompt: str) -> str:
    """Tag an LLM call by scanning the prompt for known markers."""
    p = prompt or ""
    if "GRAFT Sufficiency Judge" in p:
        return "graft_triage"              # MUST be 0 in the self-flag design
    if "Answer from memory (with sufficiency)" in p:
        return "answer_flag"               # Pass 1 / Pass 3 answer + flag
    if "fraction of the reference answer" in p:
        return "eval_judge"                # reward judge (eval only, vs gold)
    if "ReAct Answer-Solving Agent" in p:
        return "graft_react_step"          # a ReAct loop turn
    if "Answer Grounding Verification" in p:
        return "graft_react_verify"        # the grounding gate
    if "GRAFT-R: Final Decision" in p:
        return "graft_react_decide"        # the forced post-loop decision
    if "Paraphrase the question" in p:
        return "paraphrase_probe"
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
        rec = {
            "tag": _classify_prompt(prompt),
            "prompt_tokens": _ntok(prompt),
            "resp_tokens": _ntok(resp or ""),
        }
        with self._lock:
            self.calls.append(rec)
        return resp

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def breakdown(self) -> Dict[str, Any]:
        by_tag: Dict[str, Dict[str, int]] = {}
        for c in self.calls:
            t = by_tag.setdefault(c["tag"], {"count": 0, "prompt_tokens": 0, "resp_tokens": 0})
            t["count"] += 1
            t["prompt_tokens"] += c["prompt_tokens"]
            t["resp_tokens"] += c["resp_tokens"]
        return {
            "by_tag": by_tag,
            "triage_calls": by_tag.get("graft_triage", {}).get("count", 0),
            "total_calls": len(self.calls),
            "total_tokens": sum(c["prompt_tokens"] + c["resp_tokens"] for c in self.calls),
        }


# ---------------------------------------------------------------------------
# Capture graph_repair_agent INFO logs (write-back / rejection reasons)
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
# SDK factory (mirror run_graft_selfflag.py)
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
            provider=LLM_PROVIDER, model=LLM_MODEL,
            api_key_env=None, max_tokens=16000,  # provider default key env
        ),
        embedding=EmbeddingSettings(
            model=EMBEDDING_MODEL, provider=EMBEDDING_PROVIDER, api_key_env=None,
        ),
    )
    return create_default_sdk(settings, agent_id=AGENT_ID)


def _graftr_fact_count(db_path: Path) -> int:
    """Count GRAFT-R memoized answer nodes (node_id LIKE 'fact-graftr-%')."""
    if not db_path.exists():
        return 0
    con = sqlite3.connect(str(db_path))
    try:
        cur = con.cursor()
        cur.execute("SELECT count(*) FROM nodes WHERE node_id LIKE 'fact-graftr-%'")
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
# Deterministic retrieval-set capture (the noise-free displacement signal).
#
# The ranked (node_id, score) list from the LTM retriever is DETERMINISTIC given
# a DB + query (embeddings + PPR are fixed). The edited DB differs from the
# original ONLY by the added fact-graftr-* nodes, so any change in a question's
# ranked set between the two DBs is 100% attributable to GRAFT -- independent of
# LLM/judge noise. We reuse ONE canonical options builder everywhere (Pass 1,
# Pass 3, and the ablation run) so every comparison is apples-to-apples.
# ---------------------------------------------------------------------------

def _canonical_retrieve_opts(filters, ppr_w):
    """RetrieveOptions mirroring the main answer path's sdk.retrieve(...) kwargs."""
    from gaama.services.interfaces import RetrieveOptions
    return RetrieveOptions(
        filters=filters, budget=PPR_BUDGET, sources="ltm",
        ppr_score_weight=ppr_w, sim_score_weight=PPR_SIM_WEIGHT,
        semantic_only=False, expansion_depth=PPR_EXPANSION_DEPTH,
        max_memory_words=MAX_MEMORY_WORDS,
    )


def _capture_ranked_nodes(retriever, question: str, opts) -> List[Dict[str, Any]]:
    """Return the ranked [{node_id, score}] the retriever surfaces for a query."""
    try:
        _pack, scored = retriever.retrieve(question, opts)
    except Exception as e:  # keep eval alive; empty capture is handled downstream
        logging.getLogger(__name__).warning("retrieval capture failed: %s", e)
        return []
    out: List[Dict[str, Any]] = []
    for nid, _content, score in scored:
        if nid:
            try:
                out.append({"node_id": nid, "score": round(float(score), 5)})
            except (TypeError, ValueError):
                out.append({"node_id": nid, "score": None})
    return out


# ---------------------------------------------------------------------------
# Paraphrase probe (optional): does the memoized answer get retrieved by
# paraphrases of the solved question? This is the memoization value-prop.
# ---------------------------------------------------------------------------

def _gen_paraphrases(llm: Any, question: str, n: int) -> List[str]:
    prompt = (
        "Paraphrase the question below into "
        f"{n} distinct alternative phrasings that a different user might ask to "
        "get the same answer. Keep the meaning identical; vary wording/structure.\n\n"
        f"Question: {question}\n\n"
        'Respond as JSON only: {"paraphrases": ["...", "..."]}'
    )
    raw = (llm.complete(prompt, max_tokens=512, temperature=0) or "").strip()
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
        out = data.get("paraphrases", [])
        return [str(x).strip() for x in out if str(x).strip()][:n] if isinstance(out, list) else []
    except (json.JSONDecodeError, TypeError, ValueError):
        return []


def _paraphrase_probe(retriever, llm, probe_items, n_para, probe_opts) -> Dict[str, Any]:
    """For each solved question, paraphrase it and check whether a fact-graftr-*
    node is retrieved (and at what rank). Returns aggregate hit stats."""
    total = hits = 0
    ranks: List[int] = []
    details: List[Dict[str, Any]] = []
    for item in probe_items:
        q = item["question"]
        node_id = item.get("node_written")
        for para in _gen_paraphrases(llm, q, n_para):
            total += 1
            try:
                _pack, scored = retriever.retrieve(para, probe_opts)
            except Exception:
                scored = []
            hit_rank = None
            for rank, (nid, _c, _s) in enumerate(scored, start=1):
                if isinstance(nid, str) and nid.startswith("fact-graftr-"):
                    hit_rank = rank
                    break
            if hit_rank is not None:
                hits += 1
                ranks.append(hit_rank)
            details.append({"orig": q, "paraphrase": para, "target_node": node_id,
                            "hit": hit_rank is not None, "rank": hit_rank})
    return {
        "n_probes": total,
        "n_hits": hits,
        "hit_rate": round(hits / total, 4) if total else 0.0,
        "avg_hit_rank": round(sum(ranks) / len(ranks), 2) if ranks else None,
        "details": details,
    }


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(sample_id: str, source_db: Path, tau: float, ppr_w: float,
        max_iters: int, max_searches: int, n_para: int,
        relax_dedup: bool = False, strict_grounding: bool = False) -> Dict[str, Any]:
    from gaama.core import QueryFilters, Scope, RetrievalBudget
    from gaama.core.types import GRAFTConfig
    from gaama.services.interfaces import RetrieveOptions
    from gaama.services.graph_repair_agent import ReActGraphRepairer
    from gaama.services import answer_from_memory, triage_sufficiency
    from locomo_eval import (
        load_dataset, _trim_memory_pack, _compute_hypothesis_reward,
        save_results_jsonl,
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
    graftr_before = _graftr_fact_count(work_db)
    print(f"[{sample_id}] work DB nodes={nodes_before}, pre-existing graftr facts={graftr_before}", flush=True)

    # ---- capture graph_repair_agent edit logs ----
    gr_logger = logging.getLogger("gaama.services.graph_repair_agent")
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
    # PASS 1 -- answer + self-flag + baseline judge (identical to self-flag)
    # =====================================================================
    def _eval_one(sdk_, counter_, q_idx: int, qa: Dict[str, Any],
                  do_triage: bool = True) -> Dict[str, Any]:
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
        # Deterministic ranked retrieval-set capture (same options as the answer
        # path). Pass 1 runs on the ORIGINAL graph, Pass 3 on the EDITED graph, so
        # comparing these two per question isolates GRAFT's retrieval footprint.
        ranked = _capture_ranked_nodes(
            sdk_._orchestrator._ltm_retriever, question,
            _canonical_retrieve_opts(filters, ppr_w),
        )
        graftr_ranks = [i + 1 for i, r in enumerate(ranked)
                        if str(r["node_id"]).startswith("fact-graftr-")]
        # Two-call design: (1) plain answer (full answer quality, = the 78.6 path),
        # (2) a minimal separate triage call deciding whether to flag for GRAFT.
        answer = answer_from_memory(
            question, pack, llm=counter_, model=EVAL_MODEL, temperature=0,
        )
        suff = (triage_sufficiency(question, retrieved_text, counter_, model=EVAL_MODEL,
                                   temperature=0) if do_triage else 1.0)
        judged = _compute_hypothesis_reward(question, gt, answer, counter_,
                                            llm_model=EVAL_MODEL, temperature=0)
        return {
            "question_idx": q_idx, "category": category,
            "question_type": CATEGORY_NAMES.get(category, f"cat{category}"),
            "question": question, "answer": gt, "hypothesis": answer,
            "sufficiency": suff, "flagged": bool(suff < tau),
            "reward": judged["reward"], "justification": judged["justification"],
            "retrieved_words": len(retrieved_text.split()),
            "retrieved_ranked": ranked,
            "retrieved_node_ids": [r["node_id"] for r in ranked],
            "graftr_ranks": graftr_ranks,  # 1-indexed positions of any graftr node
        }

    def _eval_all(sdk_, counter_, do_triage: bool = True) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        workers = min(MAX_WORKERS, len(questions))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_eval_one, sdk_, counter_, i, qa, do_triage): i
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
    # PASS 2 -- ReAct solve+memoize on flagged questions (pre_flagged=True)
    # =====================================================================
    print(f"[{sample_id}] PASS 2: ReAct solve on {len(flagged)} flagged "
          f"(max_iters={max_iters}, max_searches={max_searches}) ...", flush=True)
    orch = sdk._orchestrator
    graft_config = GRAFTConfig(
        enabled=True,
        react_max_iters=max_iters,               # HARD loop bound
        react_max_searches=max_searches,
        react_search_k=GRAFT_SUB_BUDGET_FACTS,
        derived_answer_belief=DERIVED_ANSWER_BELIEF,
        min_writeback_confidence=0.6,
        require_answer_grounding=True,
        dedup_writeback_against_existing_facts=not relax_dedup,  # Test A: relax
        grounding_lenient=not strict_grounding,  # lenient by default (recall)
    )
    print(f"[{sample_id}] dedup_writeback_against_existing_facts="
          f"{not relax_dedup} (relax_dedup={relax_dedup})", flush=True)
    react = ReActGraphRepairer(
        node_store=orch._node_store, graph_store=orch._graph_store,
        vector_store=orch._vector_store, embedder=orch._embedder,
        llm=counter, retriever=orch._ltm_retriever, config=graft_config,
    )
    sub_opts = RetrieveOptions(
        filters=filters,
        budget=RetrievalBudget(max_facts=GRAFT_SUB_BUDGET_FACTS, max_reflections=0,
                               max_episodes=GRAFT_SUB_BUDGET_EPISODES),
        sources="ltm", semantic_only=False,
        ppr_score_weight=ppr_w, sim_score_weight=PPR_SIM_WEIGHT,
        expansion_depth=PPR_EXPANSION_DEPTH, max_memory_words=GRAFT_SUB_MAX_MEMORY_WORDS,
    )

    pass2_repairs: List[Dict[str, Any]] = []
    n_answered = n_grounded = n_written = 0
    total_iters = 0
    stop_hist: Dict[str, int] = {}
    angle_hist: Dict[str, int] = {}
    write_precisions: List[float] = []        # judge ephemeral rep.answer vs gold
    write_precisions_stored: List[float] = []  # judge PERSISTED answer_fact_text vs gold
    # Solve mutates the DB -> run serially to avoid SQLite write races.
    for r in flagged:
        question = r["question"]
        try:
            pack, _scored = orch._ltm_retriever.retrieve(question, sub_opts)
            rep = react.solve_and_writeback(
                query=question, memory_pack=pack, scope=scope, filters=filters,
                retrieve_options=sub_opts, hypothesis=r["hypothesis"],
                pre_flagged=True,
            )
            total_iters += rep.iterations
            stop_hist[rep.stop_reason] = stop_hist.get(rep.stop_reason, 0) + 1
            for a in rep.angles_used:
                angle_hist[a] = angle_hist.get(a, 0) + 1
            if rep.answer_found:
                n_answered += 1
            if rep.grounded:
                n_grounded += 1
            wp = wp_stored = None
            if rep.node_written:
                n_written += 1
                # Write-precision (ephemeral): is rep.answer correct vs gold?
                pj = _compute_hypothesis_reward(question, r["answer"], rep.answer, counter,
                                                llm_model=EVAL_MODEL, temperature=0)
                wp = pj["reward"]
                write_precisions.append(wp)
                # Write-precision (persisted): is the ACTUAL memoized node text
                # (answer_fact_text) correct vs gold? This is what future queries
                # will retrieve, so it -- not rep.answer -- is the honest signal.
                if rep.answer_fact_text:
                    pj2 = _compute_hypothesis_reward(question, r["answer"],
                                                     rep.answer_fact_text, counter,
                                                     llm_model=EVAL_MODEL, temperature=0)
                    wp_stored = pj2["reward"]
                    write_precisions_stored.append(wp_stored)
            pass2_repairs.append({
                "write_precision": wp,
                "write_precision_stored": wp_stored,
                "question_idx": r["question_idx"], "question": question,
                "category": r["category"], "sufficiency": r["sufficiency"],
                "iterations": rep.iterations, "stop_reason": rep.stop_reason,
                "angles_used": rep.angles_used, "tools_called": rep.tools_called,
                "answer": rep.answer, "answer_fact_text": rep.answer_fact_text,
                "answer_found": rep.answer_found,
                "grounded": rep.grounded, "confidence": rep.confidence,
                "forced_decision": rep.forced_decision,
                "node_written": rep.node_written, "give_up_reason": rep.give_up_reason,
                "llm_calls": rep.llm_calls, "scratchpad": rep.scratchpad,
            })
            if rep.node_written:
                print(f"  [solve {r['question_idx']}] +answer it={rep.iterations} "
                      f"stop={rep.stop_reason}  {question[:48]}", flush=True)
        except Exception as e:
            print(f"  [solve {r['question_idx']}] ERROR: {e}", flush=True)
            pass2_repairs.append({"question_idx": r["question_idx"],
                                  "question": question, "error": str(e)})

    graftr_after = _graftr_fact_count(work_db)
    wp_mean = round(sum(write_precisions) / len(write_precisions), 3) if write_precisions else None
    wp_stored_mean = (round(sum(write_precisions_stored) / len(write_precisions_stored), 3)
                      if write_precisions_stored else None)
    print(f"[{sample_id}] PASS 2 done: answered={n_answered} grounded={n_grounded} "
          f"written={n_written} write_precision(ephemeral)={wp_mean} "
          f"write_precision(stored)={wp_stored_mean}; "
          f"graftr facts in DB now {graftr_after}", flush=True)

    # =====================================================================
    # PASS 3 -- re-evaluate ALL questions on the repaired graph (fresh SDK)
    # =====================================================================
    print(f"[{sample_id}] PASS 3: re-evaluate all questions ...", flush=True)
    sdk2 = _make_sdk(sdir)
    counter2 = CountingLLM(sdk2._orchestrator._extractor._llm)
    sdk2._orchestrator._extractor._llm = counter2
    final = _eval_all(sdk2, counter2, do_triage=False)  # pass 3 needs only the plain answer
    final_overall = sum(r["reward"] for r in final) / len(final) if final else 0.0
    print(f"[{sample_id}] PASS 3 done: final reward={final_overall:.4f}", flush=True)

    # =====================================================================
    # OPTIONAL -- paraphrase probe on the memoized answers
    # =====================================================================
    probe: Dict[str, Any] = {}
    if n_para > 0 and n_written > 0:
        print(f"[{sample_id}] PROBE: {n_para} paraphrase(s) x {n_written} memoized answers ...", flush=True)
        probe_opts = RetrieveOptions(
            filters=filters, budget=PPR_BUDGET, sources="ltm",
            ppr_score_weight=ppr_w, sim_score_weight=PPR_SIM_WEIGHT,
            semantic_only=False, expansion_depth=PPR_EXPANSION_DEPTH,
            max_memory_words=MAX_MEMORY_WORDS,
        )
        probe_items = [p for p in pass2_repairs if p.get("node_written")]
        probe = _paraphrase_probe(sdk2._orchestrator._ltm_retriever, counter2,
                                  probe_items, n_para, probe_opts)
        print(f"[{sample_id}] PROBE done: hit_rate={probe['hit_rate']} "
              f"({probe['n_hits']}/{probe['n_probes']}) avg_rank={probe['avg_hit_rank']}", flush=True)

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

    calls1 = counter.breakdown()
    calls3 = counter2.breakdown()

    result = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "sample_id": sample_id, "strategy": "react",
            "source_db": str(source_db), "work_db": str(work_db),
            "tau": tau, "ppr_weight": ppr_w, "sim_weight": PPR_SIM_WEIGHT,
            "expansion_depth": PPR_EXPANSION_DEPTH, "max_memory_words": MAX_MEMORY_WORDS,
            "react_max_iters": max_iters, "react_max_searches": max_searches,
            "derived_answer_belief": DERIVED_ANSWER_BELIEF, "relax_dedup": relax_dedup,
            "grounding_lenient": not strict_grounding,
            "llm_model": LLM_MODEL, "eval_model": EVAL_MODEL,
            "elapsed_sec": round(time.time() - t_start, 1),
        },
        "db_stats": {
            "nodes_before": nodes_before, "graftr_facts_before": graftr_before,
            "graftr_facts_after": graftr_after,
            "graftr_facts_added_in_db": graftr_after - graftr_before,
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
            "n_answered": n_answered, "n_grounded": n_grounded, "n_written": n_written,
            "write_precision_mean": (round(sum(write_precisions) / len(write_precisions), 4)
                                     if write_precisions else None),
            "n_write_scored": len(write_precisions),
            "write_precision_stored_mean": (
                round(sum(write_precisions_stored) / len(write_precisions_stored), 4)
                if write_precisions_stored else None),
            "n_write_scored_stored": len(write_precisions_stored),
            "answer_found_rate": round(n_answered / len(flagged), 4) if flagged else 0.0,
            "avg_iterations": round(total_iters / len(flagged), 2) if flagged else 0.0,
            "stop_reason_hist": stop_hist, "angle_hist": angle_hist,
            "paraphrase_probe": {k: v for k, v in probe.items() if k != "details"},
        },
        "llm_calls": {
            "pass1_and_pass2": calls1,
            "pass3": calls3,
            "triage_calls_total": calls1["triage_calls"] + calls3["triage_calls"],
            "note": "triage_calls_total MUST be 0 -- sufficiency comes from the answer_flag call",
        },
        "graph_repair_agent_log": log_handler.records,
        "pass1": pass1,
        "pass2_repairs": pass2_repairs,
        "pass3": [
            {"question_idx": r.get("question_idx"), "category": r.get("category"),
             "question_type": r.get("question_type"), "question": r.get("question"),
             "hypothesis": r.get("hypothesis"), "reward": r.get("reward"),
             "justification": r.get("justification")}
            for r in sorted(final, key=lambda x: x.get("question_idx", 0))
        ],
        "paraphrase_probe_details": probe.get("details", []),
    }

    # ---- write logs ----
    log_path = sdir / "run_log.json"
    log_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{sample_id}] JSON log -> {log_path}", flush=True)
    save_results_jsonl([{**r, "sample_id": sample_id} for r in pass1],
                       sdir / "pass1_baseline.jsonl")
    save_results_jsonl([{**r, "sample_id": sample_id} for r in final],
                       sdir / "pass3_final.jsonl")

    return result


def _run_one_safe(args_tuple) -> Dict[str, Any]:
    (sample_id, source_db, tau, ppr, max_iters, max_searches, n_para,
     relax_dedup, strict_grounding) = args_tuple
    try:
        return run(sample_id, Path(source_db), tau, ppr, max_iters, max_searches, n_para,
                   relax_dedup, strict_grounding)
    except Exception as e:
        import traceback
        return {"meta": {"sample_id": sample_id}, "error": str(e),
                "traceback": traceback.format_exc()}


def _print_result(res: Dict[str, Any]) -> None:
    if res.get("error"):
        print(f"  {res['meta'].get('sample_id','?'):<10} ERROR: {res['error']}", flush=True)
        return
    s = res["summary"]; lc = res["llm_calls"]
    probe = s.get("paraphrase_probe", {})
    probe_str = f" probe={probe.get('hit_rate')}" if probe else ""
    print(f"  {res['meta']['sample_id']:<10} n={s['n_questions']:>4} "
          f"flag={s['n_flagged']:>3}({s['flag_rate']*100:4.1f}%) "
          f"base={s['baseline_overall']:.4f} final={s['final_overall']:.4f} "
          f"d={s['delta_overall']:+.4f} wrote={s['n_written']}(prec={s.get('write_precision_mean')}) "
          f"it={s['avg_iterations']} triage={lc['triage_calls_total']}{probe_str}", flush=True)


def _aggregate(results: List[Dict[str, Any]], tau: float, ppr: float) -> Dict[str, Any]:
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
    total_probe_hits = sum(r["summary"].get("paraphrase_probe", {}).get("n_hits", 0) for r in ok)
    total_probes = sum(r["summary"].get("paraphrase_probe", {}).get("n_probes", 0) for r in ok)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "strategy": "react", "tau": tau, "ppr_weight": ppr,
        "n_samples_ok": len(ok), "n_samples_failed": len(results) - len(ok),
        "total_questions": sum(r["summary"]["n_questions"] for r in ok),
        "total_flagged": sum(r["summary"]["n_flagged"] for r in ok),
        "overall_baseline": _micro("baseline_overall"),
        "overall_final": _micro("final_overall"),
        "overall_delta": round(_micro("final_overall") - _micro("baseline_overall"), 4),
        "baseline_by_category": base_cat, "final_by_category": final_cat,
        "delta_by_category": delta_cat,
        "total_written": sum(r["summary"]["n_written"] for r in ok),
        "total_answered": sum(r["summary"]["n_answered"] for r in ok),
        "total_facts_in_db": sum(r["db_stats"]["graftr_facts_added_in_db"] for r in ok),
        "triage_calls_total": sum(r["llm_calls"]["triage_calls_total"] for r in ok),
        "total_llm_tokens": sum(r["llm_calls"]["pass1_and_pass2"]["total_tokens"]
                                + r["llm_calls"]["pass3"]["total_tokens"] for r in ok),
        "paraphrase_probe": {
            "n_probes": total_probes, "n_hits": total_probe_hits,
            "hit_rate": round(total_probe_hits / total_probes, 4) if total_probes else None,
        },
        "per_sample": {r["meta"]["sample_id"]: r["summary"] for r in ok},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="GRAFT-R (ReAct solve+memoize) on LoCoMo.")
    ap.add_argument("--sample", type=str, nargs="+", default=["conv-26"],
                    help="Sample id(s), or 'all' for all 10 in parallel.")
    ap.add_argument("--tau", type=float, default=DEFAULT_TAU)
    ap.add_argument("--ppr", type=float, default=PPR_WEIGHT)
    ap.add_argument("--max-iters", type=int, default=DEFAULT_MAX_ITERS,
                    help="HARD cap on ReAct loop turns per question.")
    ap.add_argument("--max-searches", type=int, default=DEFAULT_MAX_SEARCHES)
    ap.add_argument("--paraphrase", type=int, default=0,
                    help="If >0, probe each memoized answer with N paraphrases.")
    ap.add_argument("--relax-dedup", action="store_true",
                    help="Test A: allow memoizing an answer even if a near-duplicate "
                         "fact already exists (query-shaped restatement for retrievability).")
    ap.add_argument("--strict-grounding", action="store_true",
                    help="Use strict verbatim entailment for the grounding gate "
                         "(default: lenient -- accept directly-supported/implied answers).")
    ap.add_argument("--procs", type=int, default=5, help="Parallel sample processes for 'all'.")
    ap.add_argument("--source-db", type=str, default=str(DEFAULT_SOURCE_DB))
    args = ap.parse_args()

    samples = SAMPLE_IDS if args.sample == ["all"] else args.sample

    print("=" * 74)
    print(f"GRAFT-R (ReAct) -- {len(samples)} sample(s)  tau={args.tau} ppr={args.ppr} "
          f"max_iters={args.max_iters} max_searches={args.max_searches} paraphrase={args.paraphrase} "
          f"relax_dedup={args.relax_dedup} grounding={'strict' if args.strict_grounding else 'lenient'}")
    print(f"  samples: {', '.join(samples)}")
    print(f"  source (pre-GRAFT) DB: {args.source_db}")
    print("=" * 74)

    t0 = time.time()
    work = [(sid, args.source_db, args.tau, args.ppr, args.max_iters, args.max_searches,
             args.paraphrase, args.relax_dedup, args.strict_grounding)
            for sid in samples]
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
        print(f"  answered/written : {agg['total_answered']} / {agg['total_written']}")
        print(f"  facts in DB      : {agg['total_facts_in_db']}")
        if agg["paraphrase_probe"]["hit_rate"] is not None:
            print(f"  paraphrase probe : hit_rate={agg['paraphrase_probe']['hit_rate']} "
                  f"({agg['paraphrase_probe']['n_hits']}/{agg['paraphrase_probe']['n_probes']})")
        print(f"  TRIAGE CALLS     : {agg['triage_calls_total']}   (target 0)")
        print(f"  total LLM tokens : {agg['total_llm_tokens']:,}")
        print(f"  aggregate log    : {agg_path}")
        print("=" * 74)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
