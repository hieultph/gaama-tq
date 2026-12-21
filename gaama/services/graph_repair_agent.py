"""GRAFT: offline graph repair by answer memoization (paper Section 3.5).

Knowledge graph construction is a one-time process, so a fact the extraction
LLM missed stays missing and every later question depending on it retrieves an
incomplete context.  GRAFT closes such gaps *between* sessions rather than
during answering: it adds no LLM call to the answer path, and it is
self-supervised -- it never sees a reference answer, working only from the
question, the memory retrieved for it, and its own hypothesis.

Three stages:

1. **Adequacy triage** -- one short classification call per logged question
   judges whether the retrieved *memory* (not the answer produced from it)
   contains what the question asks for.  See
   :func:`gaama.services.answer_from_memory.triage_sufficiency`.
2. **Bounded ReAct investigation** -- a queued question goes to a ReAct agent
   that alternates Thought/Action/Observation over a single tool,
   ``search_memory``.  Each turn names the angle it probes (entity, temporal,
   concept, relational, episodic) so successive probes approach from
   complementary directions.  The loop is HARD-BOUNDED at
   ``config.react_max_iters`` turns with one search each, plus a no-progress
   guard that stops it once two consecutive searches return no new nodes.  On
   reaching a bound without committing, one further call forces a decision.
3. **Grounded write-back** -- see :meth:`ReActGraphRepairer._writeback_answer`
   and :mod:`gaama.services.graft_writeback`.
"""
from __future__ import annotations

import logging
from dataclasses import replace
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from uuid import uuid4

from gaama.adapters.interfaces import (
    EmbeddingAdapter,
    GraphStoreAdapter,
    LLMAdapter,
    NodeStoreAdapter,
    VectorStoreAdapter,
)
from gaama.core import (
    Edge,
    MemoryNode,
    MemoryPack,
    QueryFilters,
    RetrievalBudget,
    Scope,
)
from gaama.core.types import GRAFTConfig, ReActReport
from gaama.infra.prompt_loader import load_prompt
from gaama.services.graph_edges import make_edge
from gaama.services.graft_writeback import (
    GraftWriteBack,
    is_hedged,
    node_content_brief,
    safe_json_parse,
)
from gaama.services.interfaces import RetrievalEngine, RetrieveOptions

logger = logging.getLogger(__name__)

_NO_PROGRESS_LIMIT = 2         # consecutive unproductive searches -> force decide


class ReActGraphRepairer:
    """GRAFT: offline graph repair by answer memoization (paper Section 3.5).

    Runs a hard-bounded ReAct investigation over ``search_memory`` for a
    question whose retrieved memory was triaged inadequate, then writes the
    synthesized answer back as a single belief-capped fact node, so later
    questions touching the same material retrieve it directly.

    Write-back primitives live in :class:`GraftWriteBack` (``self._wb``).
    """

    def __init__(
        self,
        node_store: NodeStoreAdapter,
        graph_store: GraphStoreAdapter,
        vector_store: VectorStoreAdapter,
        embedder: EmbeddingAdapter,
        llm: LLMAdapter,
        retriever: RetrievalEngine,
        config: GRAFTConfig | None = None,
    ) -> None:
        self._node_store = node_store
        self._graph_store = graph_store
        self._vector_store = vector_store
        self._embedder = embedder
        self._llm = llm
        self._retriever = retriever
        self._config = config or GRAFTConfig()
        # Grounded write-back primitives (dedup, embed/upsert, concept wiring).
        self._wb = GraftWriteBack(
            node_store, graph_store, vector_store, embedder, self._config,
        )

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def solve_and_writeback(
        self,
        query: str,
        memory_pack: MemoryPack,
        scope: Scope,
        filters: QueryFilters,
        retrieve_options: RetrieveOptions | None = None,
        hypothesis: str = "",
        pre_flagged: bool | None = None,
    ) -> ReActReport:
        """Run the ReAct solve loop, then memoize a grounded answer.

        Args:
            memory_pack: memory retrieved on the first (insufficient) attempt.
            pre_flagged: triage verdict. ``False`` means triage judged the
                retrieved memory adequate, so the loop is a no-op.
                ``True``/``None`` run it.
        """
        report = ReActReport(query=query)

        # Only queued (triage-flagged) questions are investigated.
        if pre_flagged is False:
            report.stop_reason = "noop"
            return report

        max_iters = max(1, int(self._config.react_max_iters))
        max_searches = max(1, int(self._config.react_max_searches))

        initial_memory = memory_pack.to_text(include_citations=False).strip() or "(empty)"
        steps: List[str] = []                 # rendered Thought/Action/Observation blocks
        working_set: Set[str] = set()         # all node_ids seen across the loop
        searches_used = 0
        unproductive_streak = 0

        # ============================ ReAct loop ============================
        # HARD BOUND: never more than ``max_iters`` turns. This is the loop
        # limit -- the agent cannot run unbounded.
        for turn in range(1, max_iters + 1):
            report.iterations = turn
            prompt = load_prompt("graft_react_system", {
                "question": query,
                "initial_memory": initial_memory,
                "scratchpad": ("\n\n".join(steps) if steps else "(no actions yet)"),
                "max_iters": str(max_iters),
                "iters_used": str(turn),
                "max_searches": str(max_searches),
            })
            raw = self._llm.complete(prompt, max_tokens=2048, temperature=0)
            report.llm_calls += 1
            data = safe_json_parse(raw or "", self._llm, max_tokens=2048)

            thought = str(data.get("thought", "")).strip()
            action = data.get("action", {})
            if not isinstance(action, dict):
                action = {}
            tool = str(action.get("tool", "")).strip()
            args = action.get("args", {})
            if not isinstance(args, dict):
                args = {}
            report.tools_called.append(tool or "malformed")

            # -- malformed step: nudge and continue (still counts against max_iters) --
            if not tool:
                steps.append(
                    f"### Turn {turn}\n"
                    f"Thought: {thought or '(unparseable)'}\n"
                    f"Observation: Your response was not valid JSON with a 'tool'. "
                    f"Return exactly one action in the required format."
                )
                continue

            # -- terminal: finish --
            if tool == "finish":
                report.answer = str(args.get("answer", "")).strip()
                report.confidence = _as_float(args.get("confidence", 0.0))
                node_id = self._handle_finish(query, args, scope, report)
                report.stop_reason = "finish"
                report.node_written = node_id
                report.answer_found = bool(node_id) and report.grounded
                break

            # -- terminal: give_up --
            if tool == "give_up":
                report.give_up_reason = str(args.get("reason", "")).strip()
                report.stop_reason = "give_up"
                break

            # -- search_memory (bounded by max_searches) --
            if tool == "search_memory":
                if searches_used >= max_searches:
                    # Budget exhausted. Count this as no-progress so a stubborn
                    # agent that keeps searching is cut off promptly rather than
                    # burning the remaining turns up to max_iters.
                    unproductive_streak += 1
                    steps.append(
                        f"### Turn {turn}\nThought: {thought}\n"
                        f"Action: search_memory (REJECTED)\n"
                        f"Observation: Search budget exhausted ({max_searches}). "
                        f"You must now finish or give_up."
                    )
                    if unproductive_streak >= _NO_PROGRESS_LIMIT:
                        report.stop_reason = "max_searches"
                        break
                    continue
                searches_used += 1
                angle = str(args.get("angle", "")).strip()
                if angle:
                    report.angles_used.append(angle)
                subq = str(args.get("query", "")).strip()
                obs, new_ids = self._do_search(subq, filters, retrieve_options)
                fresh = [nid for nid in new_ids if nid not in working_set]
                working_set.update(new_ids)

                # no-progress guard
                if not fresh:
                    unproductive_streak += 1
                else:
                    unproductive_streak = 0
                directive = ""
                if unproductive_streak >= 1:
                    directive = ("\n(No NEW nodes from this search. Switch angle, "
                                 "or finish/give_up.)")
                steps.append(
                    f"### Turn {turn}\nThought: {thought}\n"
                    f"Action: search_memory(angle={angle!r}, query={subq!r})\n"
                    f"Observation:\n{obs}{directive}"
                )
                if unproductive_streak >= _NO_PROGRESS_LIMIT:
                    report.stop_reason = "no_progress"
                    break
                continue

            # -- unknown tool --
            steps.append(
                f"### Turn {turn}\nThought: {thought}\n"
                f"Observation: Unknown tool {tool!r}. Use search_memory, "
                f"finish, or give_up."
            )

        else:
            # for-loop fell through without break -> hit the hard turn cap
            report.stop_reason = "max_iters"

        # Forced final decision: if the loop hit a bound without the agent ever
        # committing to finish/give_up, make it decide now on the gathered
        # evidence (still behind the grounding gate). Without this, hard-to-solve
        # questions just ride to max_iters and never memoize anything.
        if (report.stop_reason in ("max_iters", "no_progress", "max_searches")
                and report.node_written is None and not report.give_up_reason):
            self._force_decision(query, "\n\n".join(steps), scope, report)

        report.scratchpad = "\n\n".join(steps)
        return report

    def _force_decision(
        self, query: str, scratchpad: str, scope: Scope, report: ReActReport,
    ) -> None:
        """One post-loop call that must return finish or give_up (no more search)."""
        prompt = load_prompt("graft_react_decide", {
            "question": query,
            "scratchpad": scratchpad or "(no actions taken)",
        })
        raw = self._llm.complete(prompt, max_tokens=1024, temperature=0)
        report.llm_calls += 1
        data = safe_json_parse(raw or "", self._llm, max_tokens=1024)
        action = data.get("action", data)
        if not isinstance(action, dict):
            action = {}
        tool = str(action.get("tool", "")).strip()
        args = action.get("args", {})
        if not isinstance(args, dict):
            args = {}

        if tool == "finish":
            report.answer = str(args.get("answer", "")).strip()
            report.confidence = _as_float(args.get("confidence", 0.0))
            node_id = self._handle_finish(query, args, scope, report)
            report.node_written = node_id
            report.answer_found = bool(node_id) and report.grounded
            report.forced_decision = "finish"
        else:
            # give_up, or any non-terminal/garbage response -> treat as give_up.
            report.give_up_reason = (str(args.get("reason", "")).strip()
                                     or "no answer found in memory")
            report.forced_decision = "give_up"

    # ------------------------------------------------------------------
    # finish handling: grounding gate -> guardrails -> write-back
    # ------------------------------------------------------------------

    def _handle_finish(
        self, query: str, args: Dict[str, Any], scope: Scope, report: ReActReport,
    ) -> Optional[str]:
        answer_fact_text = str(args.get("answer_fact_text", "")).strip()
        supporting = _as_str_list(args.get("supporting_node_ids"))
        source_eps = _as_str_list(args.get("source_episode_ids"))
        concepts = _as_str_list(args.get("concepts"))
        confidence = _as_float(args.get("confidence", 0.0))
        # Surface the PERSISTED statement so callers can judge what actually lands
        # in the graph (the node's fact_text), not just the ephemeral `answer`.
        report.answer_fact_text = answer_fact_text

        if not answer_fact_text or not supporting:
            logger.info("GRAFT finish rejected: empty answer_fact_text or no supporting nodes")
            return None
        if confidence < self._config.min_writeback_confidence:
            logger.info("GRAFT finish below confidence floor (%.2f < %.2f)",
                        confidence, self._config.min_writeback_confidence)
            return None

        # Grounding gate (the key anti-hallucination guard).
        if self._config.require_answer_grounding:
            grounded, reason = self._verify_grounding(answer_fact_text, supporting)
            report.grounded = grounded
            report.llm_calls += 1
            if not grounded:
                logger.info("GRAFT grounding gate REJECTED answer: %s", reason)
                return None
        else:
            report.grounded = True

        node_id = self._write_back_answer(
            query, answer_fact_text, source_eps, concepts, confidence, scope,
        )
        if node_id:
            report.edits_executed += 1
        return node_id

    def _verify_grounding(
        self, answer_fact_text: str, supporting_node_ids: List[str],
    ) -> Tuple[bool, str]:
        nodes = list(self._node_store.get_nodes(supporting_node_ids))
        if not nodes:
            return False, "no cited supporting nodes found in the store"
        evidence = "\n".join(
            f"- [{n.node_id}] {node_content_brief(n)}" for n in nodes
        )
        lenient = (
            "The answer is STATED IN, or directly supported / strongly implied by, the "
            "evidence. ACCEPT reasonable paraphrases and short, obvious inferences -- e.g. "
            "\"loved book X\" supports \"recommended X\"; an enumerated list of a person's "
            "children supports their count; \"single parent\" supports relationship status "
            "\"single\". The inference must be one obvious step, not a chain of speculation."
        )
        strict = (
            "Every claim in the answer is stated in, or an unambiguous direct consequence of, "
            "the evidence. Reject anything paraphrased beyond recognition, guessed, or "
            "requiring an inferential leap."
        )
        prompt = load_prompt("graft_react_finish_verify", {
            "answer": answer_fact_text,
            "evidence": evidence,
            "criterion": lenient if self._config.grounding_lenient else strict,
        })
        raw = self._llm.complete(prompt, max_tokens=512, temperature=0)
        data = safe_json_parse(raw or "", self._llm, max_tokens=512)
        return bool(data.get("entailed", False)), str(data.get("reason", ""))

    # ------------------------------------------------------------------
    # write-back: ONE derived-answer fact + provenance/concept edges
    # ------------------------------------------------------------------

    def _write_back_answer(
        self,
        query: str,
        answer_fact_text: str,
        source_episode_ids: List[str],
        concepts: List[str],
        confidence: float,
        scope: Scope,
    ) -> Optional[str]:
        text = answer_fact_text.strip()

        if is_hedged(text):
            logger.info("GRAFT rejecting hedged answer: %s", text[:80])
            return None

        # Near-duplicate of an existing fact. NOTE: this is a design tension for
        # memoization — if the answer exists as a fact but was not retrieved for
        # the original query phrasing, a query-shaped restatement is exactly what
        # would help future retrieval, yet dedup blocks it. Gated by config so
        # the memoization value-prop can be tested with dedup relaxed.
        if self._config.dedup_writeback_against_existing_facts and self._wb.is_duplicate_fact(text, scope):
            logger.info("GRAFT skipping write-back; answer duplicates an existing fact: %s", text[:80])
            return None

        cap = self._config.derived_answer_belief
        belief = min(cap, max(0.1, float(confidence)))
        now = datetime.utcnow()
        node_id = f"fact-graftr-{uuid4().hex[:12]}"
        node = MemoryNode(
            node_id=node_id,
            created_at=now,
            updated_at=now,
            kind="fact",
            fact_text=text,
            belief=belief,
            scopes=[scope],
            tags={
                "source": "graft_react",
                "derived_answer": "true",
                "origin_question": query,
            },
        )
        self._wb.embed_and_upsert_node(node, scope)

        # DERIVED_FROM edges to source episodes that actually exist.
        if source_episode_ids:
            existing = self._node_store.get_nodes(source_episode_ids)
            existing_ids = {n.node_id for n in existing}
            edges: List[Edge] = [
                make_edge(node_id, ep_id, "DERIVED_FROM")
                for ep_id in source_episode_ids if ep_id in existing_ids
            ]
            if edges:
                self._graph_store.upsert_edges(edges)

        # ABOUT_CONCEPT edges (creates concept nodes if missing).
        if concepts:
            self._wb.connect_to_concepts(node_id, concepts, scope)

        logger.info("GRAFT memoized answer [%s] (belief=%.2f): %s",
                    node_id, belief, text[:80])
        return node_id

    # ------------------------------------------------------------------
    # Tools (no LLM)
    # ------------------------------------------------------------------

    def _do_search(
        self,
        subquery: str,
        filters: QueryFilters,
        retrieve_options: RetrieveOptions | None,
    ) -> Tuple[str, List[str]]:
        """Retrieve for a sub-query using GAAMA's real LTM retrieval and return
        (observation_text, node_ids).

        Shows the FULL budgeted pack -- facts AND episodes -- exactly as the main
        answer path retrieves it. Episodes carry the dated raw turns needed to
        resolve relative dates, so they must NOT be dropped: scored_items is
        ordered facts-first, episodes-last, so truncating to a small top-k would
        silently discard every episode. The retrieval budget already caps counts
        per kind; we surface all of them.
        """
        if not subquery:
            return "  (empty query)", []
        if retrieve_options is not None:
            opts = replace(retrieve_options)
        else:
            opts = RetrieveOptions(
                filters=filters,
                budget=RetrievalBudget(
                    max_facts=self._config.react_search_k, max_reflections=1,
                    max_episodes=2 * self._config.react_search_k,
                ),
                sources="ltm",
                max_memory_words=800,
            )
        try:
            _pack, scored = self._retriever.retrieve(subquery, opts)
        except Exception as e:  # keep the loop alive on a bad sub-query
            logger.warning("GRAFT search failed: %s", e)
            return f"  (search error: {e})", []

        # Accurate node kinds. The id prefix alone can't separate fact/concept/
        # reflection (all "entity-"); the agent needs to know which ids are
        # episodes ("ep-", the dated raw turns) vs extracted facts.
        ids = [nid for nid, _, _ in scored if nid]
        kinds: Dict[str, str] = {}
        try:
            for n in self._node_store.get_nodes(ids):
                kinds[n.node_id] = (n.kind or "").strip().lower() or "node"
        except Exception:
            pass

        # Group by kind and render Episodes FIRST (they carry the dated source
        # turns) so the agent doesn't anchor on hedge-y extracted facts (e.g.
        # "last month") sitting at the top of a flat, score-ordered list.
        node_ids: List[str] = [nid for nid, _, _ in scored if nid]
        by_kind: Dict[str, List[Tuple[str, str, float]]] = {}
        for nid, content, score in scored:
            if not nid:
                continue
            k = kinds.get(nid) or ("episode" if nid.startswith("ep-") else "fact")
            by_kind.setdefault(k, []).append((nid, content, score))

        sections: List[str] = []

        def _section(title: str, items: List[Tuple[str, str, float]]) -> None:
            if not items:
                return
            rows = [f"{title}:"]
            for nid, content, score in items:
                rows.append(f"  - [{nid}] score={score:.3f}: {str(content)}")
            sections.append("\n".join(rows))

        _section("Episodes (dated source turns)", by_kind.get("episode", []))
        _section("Facts", by_kind.get("fact", []))
        for k, items in by_kind.items():
            if k not in ("episode", "fact"):
                _section(k.capitalize(), items)

        obs = "\n\n".join(sections) if sections else "  (no results)"
        return obs, node_ids


# ---------------------------------------------------------------------------
# small coercion helpers (defensive against LLM arg shapes)
# ---------------------------------------------------------------------------

def _as_float(v: Any) -> float:
    try:
        return max(0.0, min(1.0, float(v)))
    except (TypeError, ValueError):
        return 0.0


def _as_str_list(v: Any) -> List[str]:
    if not isinstance(v, list):
        return []
    return [str(x).strip() for x in v if x is not None and str(x).strip()]
