"""Embedding adapter for OpenAI-wire providers (OpenAI, OpenRouter, compatible gateways).

Endpoint, credential env var, model namespace and headers are resolved through
the provider registry in :mod:`gaama.adapters.providers`, so embeddings can be
routed independently of chat. Build instances through
:func:`gaama.adapters.embedding_factory.create_embedding_adapter`.

Includes an in-memory cache so that repeated embed() calls for the same text
(e.g. during canonicalization → upsert) hit the cache instead of the API.
Also provides embed_batch() for batching multiple texts in a single API call.
"""
from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from typing import Optional, Sequence

from gaama.adapters.interfaces import EmbeddingAdapter
from gaama.adapters.providers import ResolvedProvider, request_extra_body, resolve_provider
from gaama.config.settings import EmbeddingSettings

logger = logging.getLogger(__name__)

_DEFAULT_CACHE_SIZE = 2048


class OpenAICompatibleEmbeddingAdapter(EmbeddingAdapter):
    """Embedding adapter using the OpenAI embeddings wire protocol, with LRU cache."""

    def __init__(
        self,
        settings: EmbeddingSettings,
        cache_size: int = _DEFAULT_CACHE_SIZE,
    ) -> None:
        self._settings = settings
        self._client = None
        self._resolved: Optional[ResolvedProvider] = None
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._cache_size = cache_size
        # GAAMA-TQ: token accounting, so runs can report embedding cost.
        self._usage_lock = threading.Lock()
        self._usage = {"calls": 0, "prompt_tokens": 0, "texts": 0}

    def _record_usage(self, response, n_texts: int) -> None:
        usage = getattr(response, "usage", None)
        with self._usage_lock:
            self._usage["calls"] += 1
            self._usage["texts"] += n_texts
            self._usage["prompt_tokens"] += int(getattr(usage, "prompt_tokens", 0) or 0)

    def usage_snapshot(self) -> dict:
        """Return a thread-safe copy of accumulated embedding API usage."""
        with self._usage_lock:
            return dict(self._usage)

    def _resolve(self) -> ResolvedProvider:
        """Resolve provider defaults lazily, so construction stays offline."""
        if self._resolved is None:
            self._resolved = resolve_provider(
                provider=getattr(self._settings, "provider", "openai"),
                model=self._settings.model,
                api_key_env=self._settings.api_key_env,
                base_url=self._settings.base_url,
                extra_headers=getattr(self._settings, "extra_headers", None),
                purpose="Embedding",
            )
        return self._resolved

    def _get_client(self):
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as e:
                raise ImportError(
                    "OpenAI-compatible embedding adapter requires the openai package. "
                    "Install with: pip install openai"
                ) from e
            self._client = OpenAI(**self._resolve().client_kwargs())
        return self._client

    def _request_kwargs(self) -> dict:
        """GAAMA-TQ: extra request options for non-OpenAI gateways (empty for OpenAI)."""
        spec = self._resolve().spec
        if spec.name == "openai":
            return {}
        kwargs: dict = {"encoding_format": "float"}  # SDK default is base64; ask gateways for plain floats
        extra_body = request_extra_body(spec)
        if extra_body:
            kwargs["extra_body"] = extra_body
        return kwargs

    @property
    def provider(self) -> str:
        """Provider name this adapter is bound to (resolves credentials)."""
        return self._resolve().spec.name

    def _cache_get(self, key: str) -> list[float] | None:
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        return None

    def _cache_put(self, key: str, value: list[float]) -> None:
        self._cache[key] = value
        self._cache.move_to_end(key)
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)

    def embed(self, text: str) -> Sequence[float]:
        text = text.strip()
        if not text:
            return []
        cached = self._cache_get(text)
        if cached is not None:
            return cached
        client = self._get_client()
        response = client.embeddings.create(
            model=self._resolve().model,
            input=text,
            **self._request_kwargs(),
        )
        self._record_usage(response, 1)
        if not response.data:
            return []
        result = list(response.data[0].embedding)
        self._cache_put(text, result)
        return result

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed multiple texts in one API call. Cached texts skip the API."""
        stripped = [t.strip() for t in texts]
        results: list[list[float] | None] = [None] * len(stripped)
        to_fetch: list[tuple[int, str]] = []  # (original_index, text)

        for i, t in enumerate(stripped):
            if not t:
                results[i] = []
                continue
            cached = self._cache_get(t)
            if cached is not None:
                results[i] = cached
            else:
                to_fetch.append((i, t))

        if to_fetch:
            batch_texts = [t for _, t in to_fetch]
            client = self._get_client()
            response = client.embeddings.create(
                model=self._resolve().model,
                input=batch_texts,
                **self._request_kwargs(),
            )
            self._record_usage(response, len(batch_texts))
            # OpenAI returns embeddings in same order as input
            for data_item in response.data:
                orig_idx, orig_text = to_fetch[data_item.index]
                emb = list(data_item.embedding)
                results[orig_idx] = emb
                self._cache_put(orig_text, emb)

        return [r if r is not None else [] for r in results]


# Back-compat alias: this class was the OpenAI-only adapter before the gateway.
OpenAIEmbeddingAdapter = OpenAICompatibleEmbeddingAdapter
