"""Gateway: build an LLM adapter for any registered provider.

Call this rather than instantiating an adapter class directly — it resolves the
provider through :mod:`gaama.adapters.providers`, so OpenAI and OpenRouter (and
any provider registered later) are configured the same way.

    LLMSettings(provider="openai",     model="gpt-4o-mini")   # OPENAI_API_KEY
    LLMSettings(provider="openrouter", model="gpt-4o-mini")   # OPENROUTER_API_KEY,
                                                              # sent as openai/gpt-4o-mini
"""
from __future__ import annotations

from typing import Callable, Dict

from gaama.adapters.interfaces import LLMAdapter
from gaama.adapters.openai_llm import OpenAICompatibleLLMAdapter
from gaama.adapters.providers import get_provider_spec, supported_providers
from gaama.config.settings import LLMSettings

# Providers whose transport is NOT the OpenAI wire protocol register a bespoke
# adapter class here; everything else shares OpenAICompatibleLLMAdapter.
_ADAPTER_OVERRIDES: Dict[str, Callable[[LLMSettings], LLMAdapter]] = {}


def register_llm_adapter(provider: str, factory: Callable[[LLMSettings], LLMAdapter]) -> None:
    """Bind a provider name to a non-OpenAI-wire adapter implementation."""
    _ADAPTER_OVERRIDES[provider.lower()] = factory


def create_llm_adapter(settings: LLMSettings) -> LLMAdapter:
    """Create an LLM adapter from settings. Provider-agnostic config."""
    # Validates the name up front so a typo fails here, not at first request.
    spec = get_provider_spec(settings.provider)
    override = _ADAPTER_OVERRIDES.get(spec.name)
    if override is not None:
        return override(settings)
    return OpenAICompatibleLLMAdapter(settings)


__all__ = ["create_llm_adapter", "register_llm_adapter", "supported_providers"]
