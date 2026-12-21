"""GPT-5.6 Luna compatibility shim for the LoCoMo pipeline.

WHY THIS EXISTS (validated against the live API, Aug 2026):
GPT-5.6 Luna is a reasoning-family model whose Chat Completions contract differs
from gpt-4o-mini in three ways that would otherwise CRASH the frozen pipeline:
  1. `temperature=0` is REJECTED  -> only the default (1) is allowed.
  2. `max_tokens` is REJECTED      -> must use `max_completion_tokens`.
  3. it is a reasoning model        -> `reasoning_effort` in {none, low, medium, high}
                                        (NOT 'minimal'); reasoning tokens bill as output.

This module makes the swap WITHOUT editing any working pipeline file. It patches
the single LLM chokepoint `gaama.adapters.openai_llm.OpenAILLMAdapter.complete`
(the only `chat.completions.create` call site in gaama/services|core|adapters) so
that every GAAMA LLM call -- construction (extractors/orchestrator) AND
answer+judge (locomo_eval) -- becomes Luna-valid.

IMPORTANT (metric integrity): this shim ONLY translates transport parameters. It
does NOT touch prompts, retrieval, the 1000-word trim, the fractional-coverage
judge, or reward computation -- those remain GAAMA's own code, byte-for-byte.

DESIGN CHOICES (documented, reversible via the constants below):
  * temperature: dropped entirely. Luna forbids 0; we do not substitute 1 silently
    inside the metric code -- we simply never send temperature, so Luna uses its
    only allowed value (1). Consequence: generation is NON-deterministic (unlike the
    temp=0 protocol). This is inherent to Luna, not a bug.
  * reasoning_effort = 'none': keeps Luna a plain chat model, matching the
    non-reasoning gpt-4o-mini protocol (an apples-to-apples *weights* swap), and
    prevents reasoning tokens from consuming the 400/512-token judge/answer budgets
    (which would truncate outputs and corrupt the metric).
"""
from __future__ import annotations

import threading
from typing import Optional

from gaama.adapters.openai_llm import OpenAILLMAdapter

LUNA_MODEL = "gpt-5.6-luna"
REASONING_EFFORT = "none"  # {none, low, medium, high}

# --- actual-usage accounting (for cost validation vs the estimate) -------------
_usage_lock = threading.Lock()
USAGE = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "empty": 0}


def _record(usage) -> None:
    if usage is None:
        return
    with _usage_lock:
        USAGE["calls"] += 1
        USAGE["prompt_tokens"] += getattr(usage, "prompt_tokens", 0) or 0
        USAGE["completion_tokens"] += getattr(usage, "completion_tokens", 0) or 0
        details = getattr(usage, "completion_tokens_details", None)
        if details is not None:
            USAGE["reasoning_tokens"] += getattr(details, "reasoning_tokens", 0) or 0


def usage_cost_usd(price_in_per_m: float = 0.20, price_out_per_m: float = 1.20) -> dict:
    """Return measured token totals + $ at Luna pricing (output includes reasoning)."""
    with _usage_lock:
        u = dict(USAGE)
    cost = u["prompt_tokens"] / 1e6 * price_in_per_m + u["completion_tokens"] / 1e6 * price_out_per_m
    return {**u, "cost_usd": round(cost, 4)}


def _luna_complete(
    self: OpenAILLMAdapter,
    prompt: str,
    *,
    system: Optional[str] = None,
    max_tokens: int = 2048,
    model: Optional[str] = None,
    temperature: Optional[float] = None,  # accepted for signature parity, then IGNORED
) -> str:
    """Drop-in replacement for OpenAILLMAdapter.complete, Luna-valid.

    Mirrors the parent exactly except: never sends `temperature`, always sends
    `max_completion_tokens`, and sets `reasoning_effort`.
    """
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    client = self._get_client()
    completion_tokens = max_tokens or self._settings.max_tokens
    kwargs = dict(
        model=model or self._settings.model,
        messages=messages,
        max_completion_tokens=completion_tokens,
    )
    if REASONING_EFFORT is not None:
        kwargs["reasoning_effort"] = REASONING_EFFORT
    # temperature deliberately omitted (Luna only supports the default).

    response = client.chat.completions.create(**kwargs)
    _record(getattr(response, "usage", None))
    if not response.choices:
        with _usage_lock:
            USAGE["empty"] += 1
        return ""
    content = (response.choices[0].message.content or "").strip()
    if not content:
        with _usage_lock:
            USAGE["empty"] += 1
    return content


_ORIGINAL_COMPLETE = OpenAILLMAdapter.complete
_patched = False


def apply_patch() -> None:
    """Idempotently route every GAAMA LLM call through the Luna-valid path."""
    global _patched
    if not _patched:
        OpenAILLMAdapter.complete = _luna_complete  # type: ignore[assignment]
        _patched = True


# Apply on import so any script that `import luna_compat` is protected.
apply_patch()
