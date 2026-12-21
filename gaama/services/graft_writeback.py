"""Shared write-back utilities for GRAFT (Section 3.5 of the paper).

These are the grounded-write-back primitives: near-duplicate rejection, hedge
rejection, node embedding/upsert, and concept wiring.  They are kept separate
from the ReAct control loop in :mod:`gaama.services.graph_repair_agent` so the
loop stays readable and the write path can be tested on its own.
"""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from typing import Any, Dict, List

from gaama.adapters.interfaces import (
    EmbeddingAdapter,
    GraphStoreAdapter,
    LLMAdapter,
    NodeStoreAdapter,
    VectorStoreAdapter,
)
from gaama.core import Edge, MemoryNode, QueryFilters, Scope
from gaama.core.types import GRAFTConfig
from gaama.infra.serialization import node_to_embed_text
from gaama.services.graph_edges import make_edge

logger = logging.getLogger(__name__)

# Phrases that mark an answer as hedged or non-committal.  A memoized fact must
# assert something; "not specified" is not an answer worth caching.
HEDGING_BLOCKLIST = [
    "not specified", "not mentioned", "not clear", "unknown",
    "may include", "not explicitly", "but it is not", "no information",
    "does not", "not recorded", "not available", "not discussed",
    "cannot determine", "unable to determine", "doesn't mention",
    "does not mention", "doesn't specify", "does not specify",
    "likely", "probably", "might", "at least",
]


def strip_json_block(text: str) -> str:
    """Remove markdown code fences around JSON if present."""
    text = text.strip()
    for pattern in (r"^```(?:json)?\s*\n?(.*?)\n?```\s*$", r"^```\s*\n?(.*?)\n?```\s*$"):
        m = re.search(pattern, text, re.DOTALL)
        if m:
            return m.group(1).strip()
    return text


def safe_json_parse(raw: str, llm: LLMAdapter, max_tokens: int = 4096) -> Dict[str, Any]:
    """Parse JSON from LLM output, with one retry on failure."""
    cleaned = strip_json_block(raw)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as e:
        logger.warning("JSON parse failed: %s -- retrying", e)
        retry_prompt = (
            f"Your previous response could not be parsed as valid JSON.\n\n"
            f"Error: {e}\n\n"
            f"Your previous output (first 500 chars):\n{raw[:500]}\n\n"
            f"Please return ONLY valid JSON with no markdown fences, no extra text."
        )
        raw2 = llm.complete(retry_prompt, max_tokens=max_tokens)
        cleaned2 = strip_json_block(raw2 or "")
        try:
            return json.loads(cleaned2)
        except json.JSONDecodeError:
            logger.error("JSON retry also failed")
            return {}


def node_content_brief(node: MemoryNode) -> str:
    """Short content string for a node (used in observations and summaries)."""
    kind = (node.kind or "").strip().lower()
    if kind == "fact":
        return (node.fact_text or "").strip()
    if kind == "episode":
        return (node.summary or "").strip()
    if kind == "reflection":
        return (node.reflection_text or "").strip()
    if kind == "concept":
        return (node.concept_label or "").strip()
    return (node.name or "").strip()


def is_hedged(text: str) -> bool:
    """True if *text* reads as non-committal and must not be memoized."""
    low = (text or "").strip().lower()
    return any(phrase in low for phrase in HEDGING_BLOCKLIST)


class GraftWriteBack:
    """Grounded write-back of a memoized answer into the knowledge graph.

    Writes exactly one fact node plus DERIVED_FROM edges to its cited source
    episodes and ABOUT_CONCEPT edges to its named concepts -- no new node or
    edge type is introduced, so a memoized answer participates in ordinary
    retrieval and PPR traversal like any other fact.
    """

    def __init__(
        self,
        node_store: NodeStoreAdapter,
        graph_store: GraphStoreAdapter,
        vector_store: VectorStoreAdapter,
        embedder: EmbeddingAdapter,
        config: GRAFTConfig | None = None,
    ) -> None:
        self._node_store = node_store
        self._graph_store = graph_store
        self._vector_store = vector_store
        self._embedder = embedder
        self._config = config or GRAFTConfig()

    def is_duplicate_fact(self, fact_text: str, scope: Scope) -> bool:
        """True if *fact_text* near-duplicates an existing node.

        Threshold is ``GRAFTConfig.dedup_similarity_threshold`` (paper: 0.90).
        """
        threshold = self._config.dedup_similarity_threshold
        filters = QueryFilters(
            agent_id=scope.agent_id, user_id=scope.user_id, task_id=scope.task_id,
        )
        results = self._vector_store.search(fact_text, filters, top_k=5, kind="node")
        for node, sim in results:
            if sim >= threshold:
                existing_text = (node.fact_text or node.summary or "").strip()
                if existing_text:
                    logger.info(
                        "Rejecting duplicate fact (sim=%.3f): '%s' ~= '%s'",
                        sim, fact_text[:60], existing_text[:60],
                    )
                    return True
        return False

    def embed_and_upsert_node(self, node: MemoryNode, scope: Scope) -> None:
        """Embed a node's text and upsert it to the node and vector stores."""
        text = node_to_embed_text(node)
        if text and self._embedder:
            emb = self._embedder.embed(text)
            if emb:
                node.embedding = list(emb)

        self._node_store.upsert_nodes([node])
        if node.embedding:
            self._vector_store.upsert_embeddings(
                [node],
                agent_id=scope.agent_id,
                user_id=scope.user_id,
                task_id=scope.task_id,
            )

    def connect_to_concepts(
        self, node_id: str, concept_labels: List[str], scope: Scope,
    ) -> None:
        """Wire a node to concept nodes via ABOUT_CONCEPT, creating any missing."""
        edges: List[Edge] = []
        for label in concept_labels:
            if not label:
                continue
            label_slug = re.sub(r"[^a-z0-9]+", "_", str(label).lower()).strip("_")
            concept_id = f"concept-{label_slug}"

            if not self._node_store.get_nodes([concept_id]):
                now = datetime.utcnow()
                concept_node = MemoryNode(
                    node_id=concept_id,
                    created_at=now,
                    updated_at=now,
                    kind="concept",
                    concept_label=str(label),
                    scopes=[scope],
                    tags={"source": "graft"},
                )
                self.embed_and_upsert_node(concept_node, scope)

            edges.append(make_edge(node_id, concept_id, "ABOUT_CONCEPT"))

        if edges:
            self._graph_store.upsert_edges(edges)
