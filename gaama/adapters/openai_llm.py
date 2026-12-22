"""LLM adapter for OpenAI-wire providers (OpenAI, OpenRouter, any compatible gateway).

The transport is the same for every such provider, so this one class serves
them all; endpoint, credential env var, model namespace and headers come from
the provider registry in :mod:`gaama.adapters.providers`. Build instances
through :func:`gaama.adapters.llm_factory.create_llm_adapter` rather than
directly, so the provider is resolved consistently.
"""
from __future__ import annotations

import threading
from copy import deepcopy
from typing import Optional

from gaama.adapters.providers import ResolvedProvider, request_extra_body, resolve_provider
from gaama.config.settings import LLMSettings


class OpenAICompatibleLLMAdapter:
    """LLM adapter speaking the OpenAI chat-completions wire protocol."""

    def __init__(self, settings: LLMSettings) -> None:
        self._settings = settings
        self._client = None
        self._resolved: Optional[ResolvedProvider] = None
        self._usage_lock = threading.Lock()
        self._usage = {
            "calls": 0,
            "prompt_tokens": 0,
            "cached_prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "models": {},
        }

    def _resolve(self) -> ResolvedProvider:
        """Resolve provider defaults lazily, so construction stays offline."""
        if self._resolved is None:
            self._resolved = resolve_provider(
                provider=self._settings.provider,
                model=self._settings.model,
                api_key_env=self._settings.api_key_env,
                base_url=self._settings.base_url,
                extra_headers=getattr(self._settings, "extra_headers", None),
                purpose="LLM",
            )
        return self._resolved

    def _get_client(self):
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as e:
                raise ImportError(
                    "OpenAI-compatible adapter requires the openai package. "
                    "Install with: pip install openai"
                ) from e
            self._client = OpenAI(**self._resolve().client_kwargs())
        return self._client

    @property
    def provider(self) -> str:
        """Provider name this adapter is bound to (resolves credentials)."""
        return self._resolve().spec.name

    def complete(
        self,
        prompt: str,
        *,
        system: Optional[str] = None,
        max_tokens: int = 2048,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        client = self._get_client()
        completion_tokens = max_tokens or self._settings.max_tokens
        kwargs = dict(
            # Per-call overrides get the same vendor namespacing as the default.
            model=self._resolve().model_for(model),
            messages=messages,
            max_completion_tokens=completion_tokens,
        )
        if temperature is not None:
            kwargs["temperature"] = temperature
        extra_body = request_extra_body(self._resolve().spec)
        if extra_body:
            kwargs["extra_body"] = extra_body
        # Newer OpenAI models require max_completion_tokens; older ones accept it too.
        response = client.chat.completions.create(**kwargs)
        usage = getattr(response, "usage", None)
        if usage is not None:
            prompt_details = getattr(usage, "prompt_tokens_details", None)
            completion_details = getattr(usage, "completion_tokens_details", None)
            cached_tokens = getattr(prompt_details, "cached_tokens", 0) or 0
            reasoning_tokens = getattr(completion_details, "reasoning_tokens", 0) or 0
            response_model = getattr(response, "model", None) or kwargs["model"]
            with self._usage_lock:
                self._usage["calls"] += 1
                self._usage["prompt_tokens"] += int(getattr(usage, "prompt_tokens", 0) or 0)
                self._usage["cached_prompt_tokens"] += int(cached_tokens)
                self._usage["completion_tokens"] += int(getattr(usage, "completion_tokens", 0) or 0)
                self._usage["reasoning_tokens"] += int(reasoning_tokens)
                models = self._usage["models"]
                models[response_model] = models.get(response_model, 0) + 1
        if not response.choices:
            return ""
        return (response.choices[0].message.content or "").strip()

    def usage_snapshot(self) -> dict:
        """Return a thread-safe copy of accumulated API usage."""
        with self._usage_lock:
            return deepcopy(self._usage)


# Back-compat alias: this class was the OpenAI-only adapter before the gateway.
OpenAILLMAdapter = OpenAICompatibleLLMAdapter
