"""Schema invariants: the graph the paper describes is the graph the code builds.

These tests exist to catch drift between Section 3 of the paper and the code.
If a test here fails, either the paper or the schema changed -- reconcile them
before publishing.
"""
from __future__ import annotations

import pytest

from gaama.core import ALLOWED_EDGE_TYPES, ALLOWED_NODE_KINDS, MemoryPack, RetrievalBudget
from gaama.core.types import GRAFTConfig
from gaama.services.pagerank import DEFAULT_EDGE_TYPE_WEIGHTS


# --- Table 1 of the paper ---------------------------------------------------

def test_exactly_four_node_types():
    """Paper Section 3.1: four node types, and deliberately no entity/person type."""
    assert ALLOWED_NODE_KINDS == {"episode", "fact", "reflection", "concept"}


def test_no_entity_or_skill_node_kinds():
    """The mega-hub argument depends on there being no person-shaped node."""
    assert "entity" not in ALLOWED_NODE_KINDS
    assert "skill" not in ALLOWED_NODE_KINDS


def test_exactly_five_structural_edge_types():
    assert ALLOWED_EDGE_TYPES == {
        "NEXT", "DERIVED_FROM", "DERIVED_FROM_FACT", "HAS_CONCEPT", "ABOUT_CONCEPT",
    }


@pytest.mark.parametrize("edge_type,weight", [
    ("NEXT", 0.8),
    ("DERIVED_FROM", 0.8),
    ("DERIVED_FROM_FACT", 0.5),
    ("HAS_CONCEPT", 0.8),
    ("ABOUT_CONCEPT", 0.8),
])
def test_edge_base_weights_match_paper_table_1(edge_type, weight):
    assert DEFAULT_EDGE_TYPE_WEIGHTS[edge_type] == weight


def test_no_legacy_entity_era_edge_weights():
    """SUBJECT/OBJECT/MENTIONS etc. belong to the superseded entity schema."""
    assert set(DEFAULT_EDGE_TYPE_WEIGHTS) == ALLOWED_EDGE_TYPES


# --- Budgets and packs ------------------------------------------------------

def test_budget_has_three_retrievable_categories():
    """`concept` nodes carry no retrievable text, so there are three caps."""
    fields = set(RetrievalBudget().__dataclass_fields__)
    assert {"max_facts", "max_reflections", "max_episodes"} <= fields
    assert "max_skills" not in fields


def test_memory_pack_has_no_skills_bucket():
    fields = set(MemoryPack().__dataclass_fields__)
    assert {"facts", "reflections", "episodes"} <= fields
    assert "skills" not in fields


def test_pack_to_text_sections():
    pack = MemoryPack(facts=["f1"], reflections=["r1"], episodes=["e1"])
    text = pack.to_text()
    assert "## Facts" in text
    assert "## Reflections" in text
    assert "## Episodes" in text
    assert "Skills" not in text


# --- GRAFT configuration (paper Section 3.5 / 4.3) --------------------------

def test_graft_defaults_match_paper():
    c = GRAFTConfig()
    assert c.react_max_iters == 5            # paper: I = 5
    assert c.min_writeback_confidence == 0.6  # paper: confidence floor 0.6
    assert c.derived_answer_belief == 0.80    # paper: b = min(0.80, confidence)
    assert c.dedup_similarity_threshold == 0.90  # paper: cosine >= 0.90 rejected


def test_search_budget_guard_is_reachable():
    """One search per turn, so a search cap above the turn cap is unreachable."""
    c = GRAFTConfig()
    assert c.react_max_searches <= c.react_max_iters


def test_graft_config_has_no_superseded_pipeline_fields():
    """The decompose/plan/verify pipeline and the self-flag design are gone."""
    fields = set(GRAFTConfig().__dataclass_fields__)
    for dead in ("strategy", "use_answer_flag", "block_single_event_dated_facts",
                 "graft_fact_belief", "verify_edits_before_insert",
                 "writeback_relax_temporal_guard", "max_analysis_questions"):
        assert dead not in fields, f"{dead} should have been removed"
