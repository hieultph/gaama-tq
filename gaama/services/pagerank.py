"""Local personalized PageRank for knowledge-graph retrieval.

Implements Section 3.2, Steps 3-4 of the GAAMA paper: edge-type-aware
transition weights followed by personalized PageRank over the expanded local
subgraph.

Edge weights define transition probabilities.  Edge-type-aware base weights
control how much PPR mass flows along each relationship type.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

EdgeTuple = Tuple[str, str, float]

# ---------------------------------------------------------------------------
# Edge-type-aware base weights for PPR transition probabilities.
#
# These are w_base(t) in Eq. 2 of the paper and match Table 1 exactly.  Higher
# weight = more PPR mass flows along that edge type.  The graph schema has
# exactly these five structural edge types; there is no entity/person node
# type and therefore no entity-relation edge type.
# ---------------------------------------------------------------------------
DEFAULT_EDGE_TYPE_WEIGHTS: Dict[str, float] = {
    "NEXT":               0.8,  # Episode -> Episode (temporal succession)
    "DERIVED_FROM":       0.8,  # Fact -> Episode (provenance)
    "DERIVED_FROM_FACT":  0.5,  # Reflection -> Fact (provenance)
    "HAS_CONCEPT":        0.8,  # Episode -> Concept
    "ABOUT_CONCEPT":      0.8,  # Fact -> Concept
}

_DEFAULT_EDGE_TYPE_FALLBACK = 0.5


def personalized_pagerank(
    seed_weights: dict[str, float],
    edges: Sequence[EdgeTuple],
    *,
    alpha: float = 0.6,
    max_iterations: int = 100,
    tolerance: float = 1e-6,
) -> Dict[str, float]:
    """Compute personalized PageRank on a local subgraph (paper Eq. 3).

    ``seed_weights`` are normalized into the teleport vector ``v``.  Mass held
    by sink nodes (no outgoing edges) is redistributed according to ``v`` so
    the iteration conserves probability.

    Returns PPR scores max-normalized to [0, 1], putting them on the same
    scale as the similarity scores they are combined with in Eq. 5.
    """
    if not seed_weights:
        return {}

    total_seed = sum(seed_weights.values())
    if total_seed <= 0:
        return {nid: 0.0 for nid in seed_weights}
    v: Dict[str, float] = {nid: w / total_seed for nid, w in seed_weights.items()}

    node_ids: set[str] = set(v.keys())
    out_edges: Dict[str, List[Tuple[str, float]]] = {}
    for source_id, target_id, weight in edges:
        node_ids.add(source_id)
        node_ids.add(target_id)
        w = max(0.0, float(weight))
        out_edges.setdefault(source_id, []).append((target_id, w))

    out_degree: Dict[str, float] = {}
    for nid, targets in out_edges.items():
        out_degree[nid] = sum(w for _, w in targets)
    for nid in node_ids:
        out_degree.setdefault(nid, 0.0)

    for nid in node_ids:
        v.setdefault(nid, 0.0)

    in_contrib: Dict[str, List[Tuple[str, float]]] = {nid: [] for nid in node_ids}
    for source_id, targets in out_edges.items():
        deg = out_degree[source_id]
        if deg <= 0:
            continue
        for target_id, w in targets:
            in_contrib[target_id].append((source_id, w / deg))

    r = dict(v)
    for _ in range(max_iterations):
        sink_mass = sum(r.get(i, 0.0) for i in node_ids if out_degree[i] <= 0)
        r_new = {}
        for j in node_ids:
            incoming = (1.0 - alpha + alpha * sink_mass) * v[j]
            for i, frac in in_contrib.get(j, []):
                incoming += alpha * r.get(i, 0.0) * frac
            r_new[j] = incoming
        diff = sum(abs(r_new.get(n, 0) - r.get(n, 0)) for n in node_ids)
        r = r_new
        if diff < tolerance:
            break

    # Max-normalize to [0, 1] so PPR is on the same scale as similarity scores
    max_score = max(r.values()) if r else 0.0
    if max_score <= 0:
        return dict(r)
    return {nid: r[nid] / max_score for nid in node_ids}


def edges_from_core_edges(
    core_edges: Sequence,
    edge_type_weights: Optional[Dict[str, float]] = None,
) -> List[EdgeTuple]:
    """Convert ``Edge`` objects to ``(source_id, target_id, P_ij)`` transitions.

    Implements Eq. 2 of the paper.  Each edge's base weight is looked up from
    *edge_type_weights* (defaults to :data:`DEFAULT_EDGE_TYPE_WEIGHTS`).  Both
    directions are emitted per stored edge -- retrieval traverses the graph
    undirected, which is what makes fact -> concept -> fact paths reachable --
    then weights are per-source normalized so that for each source i,
    sum_j P_ij = 1 (row-stochastic).

    The stored ``edge.weight`` is 1.0 for every edge the schema creates (see
    ``graph_edges.make_edge``), so this reduces exactly to Eq. 2's
    ``w_base(t)``.  The factor is retained only so an externally weighted
    graph degrades gracefully.
    """
    _type_w = edge_type_weights if edge_type_weights is not None else DEFAULT_EDGE_TYPE_WEIGHTS

    directed: List[Tuple[str, str, float]] = []
    for e in core_edges:
        src = getattr(e, "source_id", None)
        tgt = getattr(e, "target_id", None)
        if src is None or tgt is None:
            continue
        edge_type = getattr(e, "edge_type", "DERIVED_FROM") or "DERIVED_FROM"
        stored_w = max(0.0, float(getattr(e, "weight", 1.0)))
        base_w = _type_w.get(edge_type, _DEFAULT_EDGE_TYPE_FALLBACK)
        w = base_w * stored_w
        directed.append((src, tgt, w))
        directed.append((tgt, src, w))

    by_source: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
    for s, t, w in directed:
        by_source[s].append((t, w))

    # Per-source normalization: P_ij = w_tilde_ij / sum_k w_tilde_ik
    out: List[EdgeTuple] = []
    for s, targets in by_source.items():
        total = sum(w for _, w in targets)
        if total <= 0:
            continue
        for t, w in targets:
            out.append((s, t, w / total))
    return out
