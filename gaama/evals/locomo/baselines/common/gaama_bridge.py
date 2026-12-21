"""GAAMA-protocol bridge for external baselines (MAGMA, HyperMem).

Fidelity anchor: this module REUSES GAAMA's own evaluation code verbatim so the
generation prompt/model, the 1000-word trim, and the fractional judge are
provably identical to a GAAMA run. A baseline only supplies, per question, a
RANKED list of retrieved memory-item strings; everything downstream is GAAMA's.

Controlled variables (all fixed at GAAMA's config):
  - generation:  gpt-4o-mini, temperature 0, max_tokens 512, answer_from_memory.md
  - judge:       gpt-4o-mini, temperature 0, fractional coverage (locomo_eval)
  - budget:      1000 words, rank-preserving
  - metric:      mean reward x100 (computed in aggregate.py)
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

# gaama/evals/locomo (so we can import locomo_eval + config exactly as GAAMA does)
_LOCOMO_DIR = Path(__file__).resolve().parents[2]
if str(_LOCOMO_DIR) not in sys.path:
    sys.path.insert(0, str(_LOCOMO_DIR))

# gaama repo root (locomo_eval also does this, but be explicit)
_REPO_ROOT = _LOCOMO_DIR.parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from gaama.core import MemoryPack, RetrievalBudget          # noqa: E402
from gaama.adapters.openai_llm import OpenAILLMAdapter       # noqa: E402
from gaama.config.settings import LLMSettings                # noqa: E402

import locomo_eval as _le                                    # noqa: E402  (answer_and_judge, _trim_memory_pack)

MAX_MEMORY_WORDS = 1000
EVAL_MODEL = "gpt-4o-mini"

# Single shared adapter == the exact adapter GAAMA uses for generation + judging.
_LLM = OpenAILLMAdapter(LLMSettings(model=EVAL_MODEL, api_key_env="OPENAI_API_KEY"))


def build_pack(ranked_texts: Sequence[str]) -> MemoryPack:
    """Place baseline-retrieved items as EPISODES with rank-descending scores.

    Rank-descending synthetic scores guarantee that GAAMA's _trim_memory_pack
    drops the *lowest-ranked* items first when enforcing the 1000-word cap, i.e.
    the truncation is rank-preserving regardless of each baseline's raw score
    scale. Empty/whitespace items are dropped.
    """
    items = [t.strip() for t in ranked_texts if t and t.strip()]
    n = len(items)
    scores = [float(n - i) for i in range(n)]  # first item highest
    return MemoryPack(episodes=list(items), scores={"episodes": scores})


def eval_question(
    sample_id: str,
    question_idx: int,
    category: int,
    question_type: str,
    question: str,
    gold: str,
    ranked_texts: Sequence[str],
) -> Dict[str, Any]:
    """Run one question end-to-end through GAAMA's generation + judge.

    Returns a dict in the exact schema of gaama LoCoMo result jsonl rows.
    """
    pack = build_pack(ranked_texts)
    # GAAMA's exact 1000-word trim (drops lowest-scored episodes to fit budget).
    pack = _le._trim_memory_pack(pack, MAX_MEMORY_WORDS, budget=RetrievalBudget())
    retrieved_text = pack.to_text(include_citations=False).strip()

    # GAAMA's exact generation + fractional judge (single source of truth).
    res = _le.answer_and_judge(question, gold, pack, _LLM, eval_model=EVAL_MODEL)

    return {
        "sample_id": sample_id,
        "question_idx": question_idx,
        "category": category,
        "question_type": question_type,
        "question": question,
        "answer": gold,
        "hypothesis": res["hypothesis"],
        "reward": res["reward"],
        "justification": res.get("justification", ""),
        "retrieved_memory": retrieved_text,
    }
