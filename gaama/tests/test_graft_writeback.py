"""Grounded write-back gates (paper Section 3.5)."""
from __future__ import annotations

from datetime import datetime

import pytest

from gaama.core import MemoryNode, Scope
from gaama.core.types import GRAFTConfig
from gaama.services.graft_writeback import (
    GraftWriteBack,
    is_hedged,
    node_content_brief,
    safe_json_parse,
    strip_json_block,
)

SCOPE = Scope(agent_id="a", user_id="u", task_id="t")
NOW = datetime(2026, 1, 1)


# --- hedge rejection --------------------------------------------------------

@pytest.mark.parametrize("text", [
    "The date is not specified in the memory.",
    "He probably went to Paris.",
    "She might have three children.",
    "At least three children.",
    "It is likely that they met in 2023.",
    "Cannot determine from the available context.",
])
def test_hedged_answers_are_rejected(text):
    assert is_hedged(text)


@pytest.mark.parametrize("text", [
    "Melanie was injured in September 2023.",
    "He has three children.",
    "They travelled to Lisbon on 2023-08-02.",
])
def test_committed_answers_are_accepted(text):
    assert not is_hedged(text)


# --- node rendering ---------------------------------------------------------

@pytest.mark.parametrize("kind,field,text", [
    ("fact", "fact_text", "a fact"),
    ("episode", "summary", "an episode"),
    ("reflection", "reflection_text", "a reflection"),
    ("concept", "concept_label", "a concept"),
])
def test_node_content_brief_reads_the_right_field(kind, field, text):
    n = MemoryNode(node_id="n", created_at=NOW, updated_at=NOW, kind=kind)
    setattr(n, field, text)
    assert node_content_brief(n) == text


# --- JSON tolerance ---------------------------------------------------------

def test_strip_json_block_handles_fences():
    assert strip_json_block('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_json_block('```\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_json_block('{"a": 1}') == '{"a": 1}'


def test_safe_json_parse_recovers_without_calling_the_llm():
    class NoLLM:
        def complete(self, *a, **k):
            raise AssertionError("should not need a retry for valid JSON")

    assert safe_json_parse('```json\n{"ok": true}\n```', NoLLM()) == {"ok": True}


def test_safe_json_parse_retries_once_then_gives_up():
    calls = []

    class BadLLM:
        def complete(self, prompt, **k):
            calls.append(prompt)
            return "still not json"

    assert safe_json_parse("not json", BadLLM()) == {}
    assert len(calls) == 1


# --- dedup gate -------------------------------------------------------------

def _wb(hits, threshold=0.90):
    class V:
        def search(self, text, filters, top_k, kind="node"):
            return hits

        def upsert_embeddings(self, *a, **k):
            pass

    return GraftWriteBack(None, None, V(), None, GRAFTConfig(dedup_similarity_threshold=threshold))


def test_near_duplicate_is_rejected_at_the_threshold():
    existing = MemoryNode(node_id="f1", created_at=NOW, updated_at=NOW,
                          kind="fact", fact_text="He has three children.")
    assert _wb([(existing, 0.95)]).is_duplicate_fact("He has 3 children.", SCOPE)


def test_below_threshold_is_not_a_duplicate():
    existing = MemoryNode(node_id="f1", created_at=NOW, updated_at=NOW,
                          kind="fact", fact_text="He likes hiking.")
    assert not _wb([(existing, 0.42)]).is_duplicate_fact("He has three children.", SCOPE)


def test_empty_candidate_text_is_not_a_duplicate():
    blank = MemoryNode(node_id="f1", created_at=NOW, updated_at=NOW, kind="fact", fact_text="")
    assert not _wb([(blank, 0.99)]).is_duplicate_fact("He has three children.", SCOPE)
