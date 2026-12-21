"""Gateway: build an embedding adapter for any registered provider.

Mirrors :mod:`gaama.adapters.llm_factory`. Embeddings carry their own provider,
so chat can run through OpenRouter while embeddings stay on OpenAI (or the
reverse) without touching the rest of the SDK.
"""
from __future__ import annotations

from typing import Callable, Dict

from gaama.adapters.interfaces import EmbeddingAdapter
from gaama.adapters.openai_embedding import OpenAICompatibleEmbeddingAdapter
from gaama.adapters.providers import get_provider_spec, supported_providers
from gaama.config.settings import EmbeddingSettings

_ADAPTER_OVERRIDES: Dict[str, Callable[[EmbeddingSettings], EmbeddingAdapter]] = {}


def register_embedding_adapter(
    provider: str, factory: Callable[[EmbeddingSettings], EmbeddingAdapter],
) -> None:
    """Bind a provider name to a non-OpenAI-wire embedding implementation."""
    _ADAPTER_OVERRIDES[provider.lower()] = factory


def create_embedding_adapter(settings: EmbeddingSettings) -> EmbeddingAdapter:
    """Create an embedding adapter from settings. Provider-agnostic config."""
    spec = get_provider_spec(getattr(settings, "provider", "openai"))
    if not spec.supports_embeddings:
        raise ValueError(
            f"Provider '{spec.name}' does not serve embeddings. "
            f"Point EmbeddingSettings.provider at one that does "
            f"(supported: {', '.join(supported_providers())})."
        )
    override = _ADAPTER_OVERRIDES.get(spec.name)
    if override is not None:
        return override(settings)
    return OpenAICompatibleEmbeddingAdapter(settings)


__all__ = ["create_embedding_adapter", "register_embedding_adapter"]
