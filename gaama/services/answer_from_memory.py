"""Generate a concise answer to a query using retrieved memory and an LLM."""
from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Tuple

from gaama.core import MemoryPack
from gaama.infra.prompt_loader import load_prompt

if TYPE_CHECKING:
    from gaama.adapters.interfaces import LLMAdapter


def answer_from_memory(
    query: str,
    memory_pack: MemoryPack,
    llm: "LLMAdapter",
    *,
    include_citations: bool = False,
    max_tokens: int = 512,
    model: str | None = None,
    temperature: float | None = None,
) -> str:
    """Generate a concise answer to the query using the memory pack and the given LLM.

    Args:
        query: The user or agent question to answer.
        memory_pack: Retrieved memory (facts, reflections, skills, episodes).
        llm: LLM adapter used to generate the answer.
        include_citations: Whether to include citations in the memory text passed to the LLM.
        max_tokens: Maximum tokens for the LLM response.
        model: Optional model name override for this call.

    Returns:
        A concise answer string. Empty if memory_pack is empty or LLM returns nothing.
    """
    memory_text = memory_pack.to_text(include_citations=include_citations).strip()
    if not memory_text:
        return ""
    prompt = load_prompt(
        "answer_from_memory",
        {"query": query, "memory_text": memory_text},
    )
    raw = llm.complete(prompt, max_tokens=max_tokens, model=model, temperature=temperature)
    return (raw or "").strip()


def triage_sufficiency(
    query: str,
    memory_text: str,
    llm: "LLMAdapter",
    *,
    max_tokens: int = 16,
    model: str | None = None,
    temperature: float | None = None,
) -> float:
    """SECOND-call triage: given a question and the RETRIEVED MEMORY it was answered
    from, decide whether that memory is adequate or the question needs GRAFT repair.

    This is a memory-adequacy judgment (question + full retrieved memory), which
    tracks where GRAFT can actually help far better than judging the finished
    (deliberately confident) answer. Returns 1.0 (sufficient) or 0.0 (needs repair).
    On parse failure returns 1.0 so a malformed response never spuriously triggers
    (costly) deep repair.
    """
    if not memory_text or not memory_text.strip():
        return 0.0  # no memory retrieved -> definitely insufficient
    prompt = load_prompt("graft_triage_mem", {"query": query, "memory_text": memory_text})
    raw = (llm.complete(prompt, max_tokens=max_tokens, model=model, temperature=temperature) or "").strip().lower()
    m = re.search(r'"?sufficient"?\s*[:=]\s*(true|false)', raw)
    if m:
        return 1.0 if m.group(1) == "true" else 0.0
    # Fallback: bare token, but only if unambiguous.
    if "false" in raw and "true" not in raw:
        return 0.0
    return 1.0


def answer_with_sufficiency(
    query: str,
    memory_pack: MemoryPack,
    llm: "LLMAdapter",
    *,
    include_citations: bool = False,
    max_tokens: int = 512,
    model: str | None = None,
    temperature: float | None = None,
) -> Tuple[str, float]:
    """Answer the query AND self-rate memory sufficiency in a single LLM call.

    Folds GRAFT's per-query sufficiency triage into the answer-generation call
    that already runs for every question, so triage costs no extra LLM call.

    Returns:
        (answer, sufficiency) where sufficiency is in [0, 1]. Returns ("", 0.0)
        on empty memory. On JSON parse failure returns (raw_text, 1.0) so a
        malformed response is treated as *sufficient* and never spuriously
        triggers (costly) deep repair.
    """
    memory_text = memory_pack.to_text(include_citations=include_citations).strip()
    if not memory_text:
        return "", 0.0
    prompt = load_prompt(
        "answer_from_memory_flagged",
        {"query": query, "memory_text": memory_text},
    )
    raw = (llm.complete(prompt, max_tokens=max_tokens, model=model, temperature=temperature) or "").strip()
    # Tolerate ```json fences / surrounding prose: grab the first {...} block.
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            data = json.loads(m.group(0))
            answer = str(data.get("answer", "")).strip()
            suf = float(data.get("sufficiency", 1.0))
            if answer:
                return answer, max(0.0, min(1.0, suf))
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
    # Parse failed -> treat as sufficient (no spurious repair); return raw text.
    return raw, 1.0
