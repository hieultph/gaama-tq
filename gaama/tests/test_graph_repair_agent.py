"""Unit tests for ReActGraphRepairer (GRAFT: ReAct solve + memoize).

Targets the ``gaama`` package (where the feature lives), so the repo root is
put on sys.path here — the shared pytest config only wires up ``sdk``.
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]  # tests/unit/x.py -> repo root
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from gaama.core import MemoryNode, MemoryPack, QueryFilters, Scope
from gaama.core.types import GRAFTConfig, ReActReport
from gaama.services.graph_repair_agent import (
    ReActGraphRepairer,
    _as_float,
    _as_str_list,
)

SCOPE = Scope(agent_id="a", user_id="u", task_id="t")
FILTERS = QueryFilters(agent_id="a", user_id="u", task_id="t")


def _now() -> datetime:
    return datetime.utcnow()


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class FakeNodeStore:
    """get_nodes echoes a node per requested id, EXCEPT 'concept-*' ids (so
    concepts are treated as not-yet-existing and get created)."""

    def __init__(self) -> None:
        self.upserted: List[MemoryNode] = []

    def get_nodes(self, ids: Sequence[str]) -> List[MemoryNode]:
        out: List[MemoryNode] = []
        for i in ids:
            if isinstance(i, str) and i.startswith("concept-"):
                continue
            out.append(MemoryNode(node_id=i, created_at=_now(), updated_at=_now(),
                                  kind="episode", summary=f"text for {i}"))
        return out

    def upsert_nodes(self, nodes: Sequence[MemoryNode]) -> None:
        self.upserted.extend(nodes)


class FakeGraphStore:
    def __init__(self) -> None:
        self.edges: List[Any] = []

    def upsert_edges(self, edges: Sequence[Any]) -> None:
        self.edges.extend(edges)

    def get_edges_for_nodes(self, ids: Sequence[str]) -> List[Any]:
        return []


class FakeVectorStore:
    def __init__(self, dup: Tuple[Any, float] | None = None) -> None:
        self._dup = dup
        self.upserts: List[MemoryNode] = []

    def upsert_embeddings(self, nodes, agent_id=None, user_id=None, task_id=None) -> None:
        self.upserts.extend(nodes)

    def search(self, text, filters, top_k=5, kind="node"):
        return [self._dup] if self._dup else []


class FakeEmbedder:
    def embed(self, text: str) -> Sequence[float]:
        return [0.1, 0.2, 0.3]


class MockLLM:
    """Scripted action responses for ReAct turns; branches to `verify` for the
    grounding-gate prompt. Repeats the last action if `repeat_last`."""

    def __init__(self, actions: List[str], verify: str = '{"entailed": true, "reason": "ok"}',
                 decide: str | None = None, repeat_last: bool = False) -> None:
        self.actions = list(actions)
        self.verify = verify
        self.decide = decide
        self.repeat_last = repeat_last
        self.idx = 0
        self.prompts: List[str] = []

    def complete(self, prompt: str, **kwargs: Any) -> str:
        self.prompts.append(prompt)
        if "Answer Grounding Verification" in prompt:
            return self.verify
        if "GRAFT-R: Final Decision" in prompt and self.decide is not None:
            return self.decide
        if self.idx < len(self.actions):
            r = self.actions[self.idx]
            self.idx += 1
            return r
        if self.repeat_last and self.actions:
            return self.actions[-1]
        return '{"thought": "done", "action": {"tool": "give_up", "args": {"reason": "exhausted"}}}'


class UniqueRetriever:
    """Fresh unique node id each call (productive searches)."""
    def __init__(self) -> None:
        self.n = 0

    def retrieve(self, query, options):
        self.n += 1
        nid = f"ep-{self.n}"
        return MemoryPack(episodes=[f"content {self.n}"]), [(nid, f"content {self.n}", 0.5)]


class EmptyRetriever:
    def retrieve(self, query, options):
        return MemoryPack(), []


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

def _make_agent(config: GRAFTConfig, llm: MockLLM, retriever,
                vector_store: FakeVectorStore | None = None,
                node_store: FakeNodeStore | None = None,
                graph_store: FakeGraphStore | None = None):
    return ReActGraphRepairer(
        node_store=node_store or FakeNodeStore(),
        graph_store=graph_store or FakeGraphStore(),
        vector_store=vector_store or FakeVectorStore(),
        embedder=FakeEmbedder(),
        llm=llm, retriever=retriever, config=config,
    )


SEARCH = '{"thought": "probe", "action": {"tool": "search_memory", "args": {"query": "x", "angle": "entity"}}}'


def _finish(fact_text: str = "Melanie started pottery classes in March 2023.",
            supporting: List[str] | None = None,
            source_eps: List[str] | None = None,
            concepts: List[str] | None = None,
            confidence: float = 0.9) -> str:
    import json
    return json.dumps({
        "thought": "i can answer",
        "action": {"tool": "finish", "args": {
            "answer": "March 2023",
            "answer_fact_text": fact_text,
            "supporting_node_ids": supporting if supporting is not None else ["ep-1"],
            "source_episode_ids": source_eps if source_eps is not None else [],
            "concepts": concepts if concepts is not None else [],
            "confidence": confidence,
        }},
    })


# ---------------------------------------------------------------------------
# Loop-bound tests (the core requirement)
# ---------------------------------------------------------------------------

def test_hard_iteration_cap_stops_the_loop():
    cfg = GRAFTConfig(react_max_iters=3, react_max_searches=99)
    agent = _make_agent(cfg, MockLLM([SEARCH], repeat_last=True), UniqueRetriever())
    rep = agent.solve_and_writeback("q", MemoryPack(), SCOPE, FILTERS)
    assert rep.iterations == 3
    assert rep.stop_reason == "max_iters"
    assert rep.node_written is None


def test_no_progress_guard_stops_on_barren_search():
    cfg = GRAFTConfig(react_max_iters=8, react_max_searches=99)
    agent = _make_agent(cfg, MockLLM([SEARCH], repeat_last=True), EmptyRetriever())
    rep = agent.solve_and_writeback("q", MemoryPack(), SCOPE, FILTERS)
    assert rep.stop_reason == "no_progress"
    assert rep.iterations == 2  # 1st unproductive warns, 2nd trips the guard


def test_search_budget_cap():
    cfg = GRAFTConfig(react_max_iters=20, react_max_searches=2)
    agent = _make_agent(cfg, MockLLM([SEARCH], repeat_last=True), UniqueRetriever())
    rep = agent.solve_and_writeback("q", MemoryPack(), SCOPE, FILTERS)
    n_search = sum(1 for t in rep.tools_called if t == "search_memory")
    assert rep.stop_reason == "max_searches"
    assert n_search == 4          # 2 executed + 2 rejected (rejected trip no-progress)
    assert rep.iterations < 20    # cut well before the hard cap


def test_iterations_never_exceed_cap_even_when_stubborn():
    cfg = GRAFTConfig(react_max_iters=4, react_max_searches=99)
    agent = _make_agent(cfg, MockLLM([SEARCH], repeat_last=True), UniqueRetriever())
    rep = agent.solve_and_writeback("q", MemoryPack(), SCOPE, FILTERS)
    assert rep.iterations <= 4


# ---------------------------------------------------------------------------
# Finish -> grounding -> write-back
# ---------------------------------------------------------------------------

def test_finish_grounded_writes_back_one_answer_fact():
    ns, gs, vs = FakeNodeStore(), FakeGraphStore(), FakeVectorStore()
    cfg = GRAFTConfig(react_max_iters=5)
    agent = _make_agent(cfg, MockLLM([_finish()]), UniqueRetriever(),
                        vector_store=vs, node_store=ns, graph_store=gs)
    rep = agent.solve_and_writeback("when did Melanie start pottery?",
                                    MemoryPack(), SCOPE, FILTERS)
    assert rep.stop_reason == "finish"
    assert rep.answer_found is True
    assert rep.grounded is True
    assert rep.node_written and rep.node_written.startswith("fact-graftr-")
    assert rep.edits_executed == 1
    assert rep.llm_calls == 2  # one ReAct turn + one grounding call
    # exactly one derived-answer fact node was written with the right shape
    facts = [n for n in ns.upserted if n.kind == "fact"]
    assert len(facts) == 1
    f = facts[0]
    assert f.tags.get("source") == "graft_react"
    assert f.tags.get("derived_answer") == "true"
    assert f.tags.get("origin_question")
    assert f.belief <= cfg.derived_answer_belief


def test_grounding_gate_rejects_ungrounded_answer():
    ns = FakeNodeStore()
    cfg = GRAFTConfig(react_max_iters=5)
    llm = MockLLM([_finish()], verify='{"entailed": false, "reason": "unsupported"}')
    agent = _make_agent(cfg, llm, UniqueRetriever(), node_store=ns)
    rep = agent.solve_and_writeback("q", MemoryPack(), SCOPE, FILTERS)
    assert rep.grounded is False
    assert rep.answer_found is False
    assert rep.node_written is None
    assert not [n for n in ns.upserted if n.kind == "fact"]


def test_low_confidence_skips_writeback_and_grounding():
    cfg = GRAFTConfig(react_max_iters=5, min_writeback_confidence=0.6)
    llm = MockLLM([_finish(confidence=0.3)])
    agent = _make_agent(cfg, llm, UniqueRetriever())
    rep = agent.solve_and_writeback("q", MemoryPack(), SCOPE, FILTERS)
    assert rep.node_written is None
    assert rep.answer_found is False
    # grounding must NOT be consulted below the confidence floor
    assert not any("Answer Grounding Verification" in p for p in llm.prompts)


def test_hedging_answer_rejected_even_if_grounded():
    ns = FakeNodeStore()
    cfg = GRAFTConfig(react_max_iters=5)
    llm = MockLLM([_finish(fact_text="It is not specified when Melanie started pottery.")])
    agent = _make_agent(cfg, llm, UniqueRetriever(), node_store=ns)
    rep = agent.solve_and_writeback("q", MemoryPack(), SCOPE, FILTERS)
    assert rep.node_written is None
    assert not [n for n in ns.upserted if n.kind == "fact"]


def test_empty_supporting_nodes_rejected():
    cfg = GRAFTConfig(react_max_iters=5)
    llm = MockLLM([_finish(supporting=[])])
    agent = _make_agent(cfg, llm, UniqueRetriever())
    rep = agent.solve_and_writeback("q", MemoryPack(), SCOPE, FILTERS)
    assert rep.node_written is None


def test_duplicate_answer_not_rewritten():
    existing = MemoryNode(node_id="fact-old", created_at=_now(), updated_at=_now(),
                          kind="fact", fact_text="Melanie started pottery classes in March 2023.")
    vs = FakeVectorStore(dup=(existing, 0.97))  # above dedup threshold
    ns = FakeNodeStore()
    cfg = GRAFTConfig(react_max_iters=5)
    agent = _make_agent(cfg, MockLLM([_finish()]), UniqueRetriever(),
                        vector_store=vs, node_store=ns)
    rep = agent.solve_and_writeback("q", MemoryPack(), SCOPE, FILTERS)
    assert rep.node_written is None
    assert not [n for n in ns.upserted if n.kind == "fact"]


# ---------------------------------------------------------------------------
# Edges & tools
# ---------------------------------------------------------------------------

def test_writeback_creates_provenance_and_concept_edges():
    ns, gs = FakeNodeStore(), FakeGraphStore()
    cfg = GRAFTConfig(react_max_iters=5)
    llm = MockLLM([_finish(source_eps=["ep-1", "ep-2"], concepts=["pottery_classes"])])
    agent = _make_agent(cfg, llm, UniqueRetriever(), node_store=ns, graph_store=gs)
    rep = agent.solve_and_writeback("q", MemoryPack(), SCOPE, FILTERS)
    assert rep.node_written
    types = {e.edge_type for e in gs.edges}
    assert "DERIVED_FROM" in types      # answer -> source episodes
    assert "ABOUT_CONCEPT" in types     # answer -> concept


def test_unknown_tool_recovers_then_finishes():
    # An unrecognized tool (read_episode was removed) is skipped with a nudge;
    # the loop advances and finishes on the next turn.
    cfg = GRAFTConfig(react_max_iters=5)
    bad = '{"thought": "try", "action": {"tool": "read_episode", "args": {"episode_id": "ep-1"}}}'
    agent = _make_agent(cfg, MockLLM([bad, _finish()]), UniqueRetriever())
    rep = agent.solve_and_writeback("q", MemoryPack(), SCOPE, FILTERS)
    assert rep.stop_reason == "finish"
    assert rep.node_written


def test_malformed_step_recovers_then_finishes():
    # A malformed turn survives _safe_json_parse's internal retry only if BOTH
    # the step response and its retry are unparseable -> the loop then emits a
    # nudge and advances to the next turn. Two bad responses feed turn 1
    # (call + retry); the finish lands on turn 2.
    cfg = GRAFTConfig(react_max_iters=5)
    agent = _make_agent(cfg, MockLLM(["not json", "still not json", _finish()]), UniqueRetriever())
    rep = agent.solve_and_writeback("q", MemoryPack(), SCOPE, FILTERS)
    assert rep.iterations == 2
    assert rep.stop_reason == "finish"
    assert rep.node_written


def test_forced_decision_finishes_after_max_iters():
    # Agent never finishes in-loop (always searches) -> loop hits max_iters ->
    # the forced decision commits a grounded answer. stop_reason stays the loop
    # bound; forced_decision records the outcome.
    ns = FakeNodeStore()
    cfg = GRAFTConfig(react_max_iters=2, react_max_searches=99)
    llm = MockLLM([SEARCH], decide=_finish(), repeat_last=True)
    agent = _make_agent(cfg, llm, UniqueRetriever(), node_store=ns)
    rep = agent.solve_and_writeback("q", MemoryPack(), SCOPE, FILTERS)
    assert rep.stop_reason == "max_iters"
    assert rep.forced_decision == "finish"
    assert rep.answer_found is True
    assert rep.node_written and rep.node_written.startswith("fact-graftr-")
    assert len([n for n in ns.upserted if n.kind == "fact"]) == 1


def test_forced_decision_gives_up_when_evidence_insufficient():
    cfg = GRAFTConfig(react_max_iters=2, react_max_searches=99)
    giveup = '{"action": {"tool": "give_up", "args": {"reason": "absent"}}}'
    agent = _make_agent(cfg, MockLLM([SEARCH], decide=giveup, repeat_last=True), UniqueRetriever())
    rep = agent.solve_and_writeback("q", MemoryPack(), SCOPE, FILTERS)
    assert rep.stop_reason == "max_iters"
    assert rep.forced_decision == "give_up"
    assert rep.give_up_reason == "absent"
    assert rep.node_written is None


def test_forced_decision_not_triggered_when_agent_gives_up_in_loop():
    # An explicit in-loop give_up should NOT trigger a forced decision.
    cfg = GRAFTConfig(react_max_iters=5)
    giveup = '{"thought": "no", "action": {"tool": "give_up", "args": {"reason": "missing"}}}'
    llm = MockLLM([giveup], decide=_finish())
    agent = _make_agent(cfg, llm, UniqueRetriever())
    rep = agent.solve_and_writeback("q", MemoryPack(), SCOPE, FILTERS)
    assert rep.stop_reason == "give_up"
    assert rep.forced_decision == ""      # never invoked
    assert rep.node_written is None


def test_give_up_writes_nothing():
    cfg = GRAFTConfig(react_max_iters=5)
    giveup = '{"thought": "not here", "action": {"tool": "give_up", "args": {"reason": "missing"}}}'
    agent = _make_agent(cfg, MockLLM([giveup]), UniqueRetriever())
    rep = agent.solve_and_writeback("q", MemoryPack(), SCOPE, FILTERS)
    assert rep.stop_reason == "give_up"
    assert rep.give_up_reason == "missing"
    assert rep.node_written is None


# ---------------------------------------------------------------------------
# Triage parity + helpers
# ---------------------------------------------------------------------------

def test_noop_when_triage_says_memory_was_adequate():
    cfg = GRAFTConfig()
    llm = MockLLM([SEARCH], repeat_last=True)
    agent = _make_agent(cfg, llm, UniqueRetriever())
    rep = agent.solve_and_writeback("q", MemoryPack(), SCOPE, FILTERS, pre_flagged=False)
    assert rep.stop_reason == "noop"
    assert rep.iterations == 0
    assert rep.llm_calls == 0
    assert len(llm.prompts) == 0


def test_preflagged_true_runs_the_loop():
    cfg = GRAFTConfig(react_max_iters=3)
    agent = _make_agent(cfg, MockLLM([SEARCH], repeat_last=True), UniqueRetriever())
    rep = agent.solve_and_writeback("q", MemoryPack(), SCOPE, FILTERS, pre_flagged=True)
    assert rep.iterations == 3
    assert rep.stop_reason == "max_iters"


def test_angles_are_recorded():
    cfg = GRAFTConfig(react_max_iters=2, react_max_searches=99)
    agent = _make_agent(cfg, MockLLM([SEARCH], repeat_last=True), UniqueRetriever())
    rep = agent.solve_and_writeback("q", MemoryPack(), SCOPE, FILTERS)
    assert "entity" in rep.angles_used


@pytest.mark.parametrize("raw,expected", [
    ("0.7", 0.7), (1.5, 1.0), (-2, 0.0), ("x", 0.0), (None, 0.0),
])
def test_as_float(raw, expected):
    assert _as_float(raw) == expected


@pytest.mark.parametrize("raw,expected", [
    (["a", None, " b "], ["a", "b"]),
    ("nope", []),
    ([], []),
    ([1, 2], ["1", "2"]),
])
def test_as_str_list(raw, expected):
    assert _as_str_list(raw) == expected
