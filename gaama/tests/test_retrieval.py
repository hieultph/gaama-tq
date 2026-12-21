"""Hybrid retrieval (paper Section 3.2) and memory packing (Section 3.3).

Uses a deterministic stub vector store, so these run offline and are stable.
"""
from __future__ import annotations

import hashlib
import math
from datetime import datetime

import pytest

from gaama.core import MemoryNode, MemoryPack, QueryFilters, RetrievalBudget, Scope
from gaama.services.interfaces import RetrieveOptions
from gaama.services.ltm_retriever import NodeKNNPageRankRetrievalEngine

NOW = datetime(2026, 1, 1)
SCOPE = Scope(agent_id="a", user_id="u", task_id="t")
FILTERS = QueryFilters(agent_id="a", user_id="u", task_id="t")


class E:
    def __init__(self, s, t, et, w=1.0):
        self.source_id, self.target_id, self.edge_type, self.weight = s, t, et, w


def mk(nid, kind, text, belief=1.0, seq=None):
    n = MemoryNode(node_id=nid, created_at=NOW, updated_at=NOW, kind=kind, belief=belief)
    n.scopes = [SCOPE]
    if kind == "fact":
        n.fact_text = text
    elif kind == "episode":
        n.summary = text
        n.sequence = seq
    elif kind == "reflection":
        n.reflection_text = text
    else:
        n.concept_label = text
    return n


@pytest.fixture
def graph():
    nodes = (
        [mk(f"fact-{i}", "fact", f"fact {i} about topic {i % 3}", 0.8 + 0.05 * (i % 4)) for i in range(12)]
        + [mk(f"ep-{i}", "episode", f"episode turn {i} text", 1.0, seq=i) for i in range(12)]
        + [mk(f"refl-{i}", "reflection", f"reflection {i}", 0.6) for i in range(4)]
        + [mk(f"concept-{i}", "concept", f"topic {i}") for i in range(3)]
    )
    edges = []
    for i in range(12):
        if i:
            edges.append(E(f"ep-{i-1}", f"ep-{i}", "NEXT"))
        edges.append(E(f"ep-{i}", f"concept-{i % 3}", "HAS_CONCEPT"))
        edges.append(E(f"fact-{i}", f"ep-{i}", "DERIVED_FROM"))
        edges.append(E(f"fact-{i}", f"concept-{i % 3}", "ABOUT_CONCEPT"))
    for i in range(4):
        edges.append(E(f"refl-{i}", f"fact-{i}", "DERIVED_FROM_FACT"))
    return nodes, edges


def _engine(nodes, edges, depth=2):
    by_id = {n.node_id: n for n in nodes}

    def sim(q, nid):
        h = hashlib.md5(f"{q}||{nid}".encode()).digest()
        return int.from_bytes(h[:4], "big") / 0xFFFFFFFF

    class V:
        def search(self, q, filters, top_k, kind="node"):
            s = sorted(((n, sim(q, n.node_id)) for n in nodes), key=lambda x: (-x[1], x[0].node_id))
            return s[:top_k]

        def compute_similarity(self, q, ids):
            return {i: sim(q, i) for i in ids}

    class G:
        def query_edges(self, seed_ids, d):
            frontier, seen, out = set(seed_ids), set(seed_ids), []
            for _ in range(max(1, d)):
                nxt = set()
                for e in edges:
                    if e.source_id in frontier or e.target_id in frontier:
                        out.append(e)
                        nxt |= {e.source_id, e.target_id}
                frontier, seen = nxt - seen, seen | nxt
            return list({(e.source_id, e.target_id, e.edge_type): e for e in out}.values())

    class N:
        def get_nodes(self, ids):
            return [by_id[i] for i in ids if i in by_id]

    return NodeKNNPageRankRetrievalEngine(
        node_store=N(), graph_store=G(), vector_store=V(),
        node_knn_k=8, ppr_alpha=0.6, ppr_max_iterations=100, expansion_depth=depth,
    )


BUDGET = RetrievalBudget(max_facts=6, max_reflections=2, max_episodes=5)


def _opts(**kw):
    return RetrieveOptions(budget=BUDGET, filters=FILTERS, max_memory_words=1000, **kw)


# --- packing ----------------------------------------------------------------

def test_per_type_caps_are_respected(graph):
    eng = _engine(*graph)
    pack, _ = eng.retrieve("a query", _opts(ppr_score_weight=0.1, sim_score_weight=1.0))
    assert len(pack.facts) <= BUDGET.max_facts
    assert len(pack.reflections) <= BUDGET.max_reflections
    assert len(pack.episodes) <= BUDGET.max_episodes


def test_episodes_are_returned_in_chronological_order(graph):
    """Paper Section 3.3: episodes are sorted chronologically for coherence."""
    nodes, edges = graph
    seq_of = {n.summary: n.sequence for n in nodes if n.kind == "episode"}
    eng = _engine(nodes, edges)
    pack, _ = eng.retrieve("a query", _opts(ppr_score_weight=0.1, sim_score_weight=1.0))
    seqs = [seq_of[t] for t in pack.episodes]
    assert seqs == sorted(seqs)


def test_concept_nodes_are_never_packed(graph):
    """Concepts are structural: they route PPR mass but carry no answer text."""
    eng = _engine(*graph)
    pack, items = eng.retrieve("a query", _opts(ppr_score_weight=0.1, sim_score_weight=1.0))
    assert not any(nid.startswith("concept-") for nid, _, _ in items)


def test_scores_align_with_returned_items(graph):
    eng = _engine(*graph)
    pack, _ = eng.retrieve("a query", _opts(ppr_score_weight=0.1, sim_score_weight=1.0))
    assert len(pack.scores["facts"]) == len(pack.facts)
    assert len(pack.scores["episodes"]) == len(pack.episodes)


# --- scoring (Eq. 5) --------------------------------------------------------

def test_ppr_weight_changes_the_ranking(graph):
    eng = _engine(*graph)
    a, _ = eng.retrieve("a query", _opts(ppr_score_weight=0.0, sim_score_weight=1.0))
    b, _ = eng.retrieve("a query", _opts(ppr_score_weight=5.0, sim_score_weight=1.0))
    assert list(a.facts) != list(b.facts) or list(a.episodes) != list(b.episodes)


def test_belief_weighting_can_be_disabled_for_the_ablation(graph, monkeypatch):
    """The published Semantic-vs-PPR ablation ran with belief weighting off."""
    eng = _engine(*graph)
    monkeypatch.setenv("GAAMA_USE_NODE_BELIEF", "0")
    off, _ = eng.retrieve("a query", _opts(ppr_score_weight=0.1, sim_score_weight=1.0))
    monkeypatch.setenv("GAAMA_USE_NODE_BELIEF", "1")
    on, _ = eng.retrieve("a query", _opts(ppr_score_weight=0.1, sim_score_weight=1.0))
    assert off.scores["facts"] != on.scores["facts"]


def test_semantic_only_path_skips_the_graph(graph):
    nodes, edges = graph

    class Boom:
        def query_edges(self, *a, **k):
            raise AssertionError("semantic_only must not touch the graph store")

    eng = _engine(nodes, edges)
    eng._graph_store = Boom()
    pack, _ = eng.retrieve("a query", _opts(semantic_only=True))
    assert pack.facts or pack.episodes


def test_empty_knn_returns_empty_pack(graph):
    nodes, edges = graph
    eng = _engine(nodes, edges)

    class Empty:
        def search(self, *a, **k):
            return []

        def compute_similarity(self, q, ids):
            return {}

    eng._vector_store = Empty()
    pack, items = eng.retrieve("a query", _opts(ppr_score_weight=0.1, sim_score_weight=1.0))
    assert not pack.facts and not pack.episodes and items == []


def test_scope_filter_excludes_other_agents(graph):
    nodes, edges = graph
    eng = _engine(nodes, edges)
    pack, items = eng.retrieve(
        "a query",
        RetrieveOptions(budget=BUDGET, filters=QueryFilters(agent_id="somebody-else"),
                        max_memory_words=1000, ppr_score_weight=0.1, sim_score_weight=1.0),
    )
    assert items == []


# --- word trimming (Section 3.3) -------------------------------------------

def test_trim_respects_word_budget():
    pack = MemoryPack(
        facts=[f"fact {i} " + "word " * 10 for i in range(20)],
        reflections=[f"refl {i} " + "word " * 10 for i in range(5)],
        episodes=[f"ep {i} " + "word " * 20 for i in range(20)],
        scores={"facts": [1 - i * 0.01 for i in range(20)],
                "reflections": [0.9] * 5,
                "episodes": [0.8 - i * 0.01 for i in range(20)]},
    )
    trimmed = pack.trim_by_words(200, budget=BUDGET)
    words = sum(len(s.split()) for s in
                list(trimmed.facts) + list(trimmed.reflections) + list(trimmed.episodes))
    assert words <= 200


def test_trim_is_idempotent():
    pack = MemoryPack(facts=["a b c"], reflections=[], episodes=["d e f"])
    once = pack.trim_by_words(100, budget=BUDGET)
    twice = once.trim_by_words(100, budget=BUDGET)
    assert list(once.facts) == list(twice.facts)
    assert list(once.episodes) == list(twice.episodes)


def test_trim_keeps_highest_scoring_episodes():
    pack = MemoryPack(
        facts=[], reflections=[],
        episodes=["low " * 30, "high " * 30],
        scores={"facts": [], "reflections": [], "episodes": [0.1, 0.9]},
    )
    trimmed = pack.trim_by_words(40, budget=BUDGET)
    assert all("high" in e for e in trimmed.episodes)
