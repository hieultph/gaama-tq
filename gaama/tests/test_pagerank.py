"""Personalized PageRank: Eq. 2-3 of the paper."""
from __future__ import annotations

import math

import pytest

from gaama.services.pagerank import (
    DEFAULT_EDGE_TYPE_WEIGHTS,
    edges_from_core_edges,
    personalized_pagerank,
)


class E:
    """Minimal stand-in for core.Edge."""

    def __init__(self, s, t, et="HAS_CONCEPT", w=1.0):
        self.source_id, self.target_id, self.edge_type, self.weight = s, t, et, w


# --- Eq. 2: transition weights ---------------------------------------------

def test_transitions_are_row_stochastic():
    edges = [E("a", "b"), E("a", "c"), E("b", "c", "NEXT")]
    trans = edges_from_core_edges(edges)
    by_source = {}
    for s, t, w in trans:
        by_source.setdefault(s, []).append(w)
    for s, weights in by_source.items():
        assert math.isclose(sum(weights), 1.0, abs_tol=1e-12), f"source {s} not normalized"


def test_edges_are_traversable_in_both_directions():
    """Retrieval traverses undirected; this is what makes fact->concept->fact work."""
    trans = edges_from_core_edges([E("fact-1", "concept-1", "ABOUT_CONCEPT")])
    pairs = {(s, t) for s, t, _ in trans}
    assert ("fact-1", "concept-1") in pairs
    assert ("concept-1", "fact-1") in pairs


def test_edge_type_changes_relative_mass():
    """DERIVED_FROM_FACT (0.5) should carry less mass than HAS_CONCEPT (0.8)."""
    trans = dict(((s, t), w) for s, t, w in edges_from_core_edges(
        [E("n", "x", "HAS_CONCEPT"), E("n", "y", "DERIVED_FROM_FACT")]))
    assert trans[("n", "x")] > trans[("n", "y")]
    assert math.isclose(trans[("n", "x")] / trans[("n", "y")], 0.8 / 0.5, rel_tol=1e-9)


def test_unknown_edge_type_uses_fallback_not_crash():
    trans = edges_from_core_edges([E("a", "b", "SOME_FUTURE_TYPE")])
    assert len(trans) == 2


def test_no_hub_dampening_parameter():
    """Hub dampening was a provable no-op (it cancels under per-source
    normalization) and was removed from the paper; it must not come back."""
    import inspect
    assert "hub_dampening_threshold" not in inspect.signature(edges_from_core_edges).parameters


def test_hub_node_mass_is_uniform_over_same_type_neighbours():
    """A degree-200 hub splits its mass evenly -- the behaviour the removed
    dampening term claimed to change but did not."""
    edges = [E("hub", f"n{i}") for i in range(200)]
    trans = {(s, t): w for s, t, w in edges_from_core_edges(edges)}
    out = [w for (s, _), w in trans.items() if s == "hub"]
    assert len(out) == 200
    assert all(math.isclose(w, 1.0 / 200, rel_tol=1e-12) for w in out)


# --- Eq. 3: the PPR iteration ----------------------------------------------

def test_empty_seeds_returns_empty():
    assert personalized_pagerank({}, []) == {}


def test_single_seed_no_edges():
    assert personalized_pagerank({"a": 1.0}, [], alpha=0.6) == {"a": 1.0}


def test_scores_are_max_normalized_to_unit_interval():
    edges = edges_from_core_edges([E("a", "b"), E("b", "c"), E("c", "d")])
    scores = personalized_pagerank({"a": 1.0}, edges, alpha=0.6)
    assert math.isclose(max(scores.values()), 1.0, abs_tol=1e-12)
    assert all(0.0 <= v <= 1.0 for v in scores.values())


def test_seed_outranks_distant_nodes():
    edges = edges_from_core_edges([E("a", "b"), E("b", "c"), E("c", "d")])
    scores = personalized_pagerank({"a": 1.0}, edges, alpha=0.6)
    assert scores["a"] > scores["b"] > scores["c"] > scores["d"]


def test_lower_alpha_concentrates_mass_on_the_seed():
    edges = edges_from_core_edges([E("a", "b"), E("b", "c")])
    low = personalized_pagerank({"a": 1.0}, edges, alpha=0.2)
    high = personalized_pagerank({"a": 1.0}, edges, alpha=0.9)
    assert low["b"] < high["b"]


def test_sink_mass_is_conserved_not_lost():
    """A dangling node must redistribute via the teleport vector."""
    scores = personalized_pagerank({"a": 1.0}, [("a", "sink", 1.0)], alpha=0.6)
    assert scores["a"] > 0
    assert scores["sink"] > 0


def test_converges_well_within_the_iteration_cap():
    edges = edges_from_core_edges([E(f"n{i}", f"n{i+1}", "NEXT") for i in range(50)])
    few = personalized_pagerank({"n0": 1.0}, edges, alpha=0.6, max_iterations=100)
    many = personalized_pagerank({"n0": 1.0}, edges, alpha=0.6, max_iterations=400)
    for k in few:
        assert math.isclose(few[k], many[k], abs_tol=1e-6)


@pytest.mark.parametrize("alpha", [0.0, 0.6, 1.0])
def test_alpha_endpoints_do_not_explode(alpha):
    edges = edges_from_core_edges([E("a", "b"), E("b", "c")])
    scores = personalized_pagerank({"a": 1.0}, edges, alpha=alpha)
    assert all(math.isfinite(v) for v in scores.values())
