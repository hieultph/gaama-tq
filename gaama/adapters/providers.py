"""Provider registry for the LLM / embedding gateway.

Every provider GAAMA talks to speaks the OpenAI wire protocol, so one transport
adapter serves all of them. What actually varies per provider is the endpoint,
which environment variable holds the credential, whether model ids need a
vendor namespace, and a couple of attribution headers. That variation lives
here as one :class:`ProviderSpec` per provider, so supporting a new provider is
a registry entry rather than a new adapter class.

Resolution order for every field is: explicit setting > provider default.
A settings object that names no provider behaves exactly as it did before this
module existed (plain OpenAI, ``OPENAI_API_KEY``, no base_url override).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Sequence, Tuple

__all__ = [
    "ProviderSpec",
    "ResolvedProvider",
    "register_provider",
    "get_provider_spec",
    "supported_providers",
    "resolve_provider",
]


@dataclass(frozen=True)
class ProviderSpec:
    """Static description of one OpenAI-wire-compatible provider.

    Attributes:
        name: Lower-case provider key used in ``LLMSettings.provider``.
        base_url: API root, or None to let the openai SDK use its default.
        api_key_envs: Environment variables tried in order for the credential.
        model_namespace: Vendor prefix auto-applied to bare model ids
            (``gpt-4o-mini`` -> ``openai/gpt-4o-mini``). Ids that already
            carry a ``/`` are passed through untouched.
        extra_headers: Headers sent on every request (attribution, routing).
        supports_embeddings: False for chat-only gateways; the embedding
            factory refuses such a provider instead of failing at call time.
    """

    name: str
    base_url: Optional[str] = None
    api_key_envs: Tuple[str, ...] = ("OPENAI_API_KEY",)
    model_namespace: Optional[str] = None
    extra_headers: Mapping[str, str] = field(default_factory=dict)
    supports_embeddings: bool = True


# OpenRouter asks callers to identify themselves; both headers are optional and
# can be overridden per-settings via ``extra_headers``.
_OPENROUTER_HEADERS = {
    "HTTP-Referer": "https://github.com/nagarro/gaama",
    "X-Title": "GAAMA",
}

_REGISTRY: Dict[str, ProviderSpec] = {}


def register_provider(spec: ProviderSpec) -> None:
    """Add or replace a provider in the registry (extension point)."""
    _REGISTRY[spec.name.lower()] = spec


def supported_providers() -> list[str]:
    return sorted(_REGISTRY)


def get_provider_spec(provider: Optional[str]) -> ProviderSpec:
    key = (provider or "openai").strip().lower()
    try:
        return _REGISTRY[key]
    except KeyError:
        raise ValueError(
            f"Unknown provider: {provider!r}. Supported: {', '.join(supported_providers())}"
        ) from None


register_provider(ProviderSpec(
    name="openai",
    base_url=None,  # openai SDK default (https://api.openai.com/v1)
    api_key_envs=("OPENAI_API_KEY",),
    model_namespace=None,
))

register_provider(ProviderSpec(
    name="openrouter",
    base_url="https://openrouter.ai/api/v1",
    # OPENAI_API_KEY is deliberately NOT a fallback here: silently spending an
    # OpenAI key against the OpenRouter endpoint would fail confusingly.
    api_key_envs=("OPENROUTER_API_KEY",),
    model_namespace="openai",
    extra_headers=_OPENROUTER_HEADERS,
))


@dataclass(frozen=True)
class ResolvedProvider:
    """Everything needed to build a client and issue one request."""

    spec: ProviderSpec
    base_url: Optional[str]
    api_key: str
    api_key_env: str
    model: str
    extra_headers: Mapping[str, str]

    def client_kwargs(self) -> dict:
        kwargs: dict = {"api_key": self.api_key}
        if self.base_url:
            kwargs["base_url"] = self.base_url
        if self.extra_headers:
            kwargs["default_headers"] = dict(self.extra_headers)
        # GAAMA-TQ: optional client retry/timeout for highly parallel runs. Unset = openai SDK
        # defaults (2 retries with backoff, honouring Retry-After), i.e. upstream behaviour.
        import os
        if os.environ.get("GAAMA_OPENAI_MAX_RETRIES"):
            kwargs["max_retries"] = int(os.environ["GAAMA_OPENAI_MAX_RETRIES"])
        if os.environ.get("GAAMA_OPENAI_TIMEOUT"):
            kwargs["timeout"] = float(os.environ["GAAMA_OPENAI_TIMEOUT"])
        return kwargs

    def model_for(self, model: Optional[str]) -> str:
        """Namespace a per-call model override the same way as the default."""
        if not model:
            return self.model
        return namespace_model(self.spec, model)


def namespace_model(spec: ProviderSpec, model: str) -> str:
    """Apply the provider's vendor prefix to a bare model id."""
    if not model:
        return model
    if not spec.model_namespace or "/" in model:
        return model
    return f"{spec.model_namespace}/{model}"


def request_extra_body(spec: ProviderSpec) -> Optional[dict]:
    """Extra JSON body for a request, or None.

    GAAMA-TQ: on OpenRouter, pin the upstream so ``openai/gpt-4o-mini`` is served
    by OpenAI itself (not another host of the same model), for comparability with
    the paper's direct-OpenAI numbers. ``GAAMA_OPENROUTER_PROVIDER`` names the
    upstream (default ``openai``); set it to an empty string to let OpenRouter route.
    Other providers are untouched.
    """
    if spec.name != "openrouter":
        return None
    upstream = os.environ.get("GAAMA_OPENROUTER_PROVIDER", "openai").strip()
    if not upstream:
        return None
    return {"provider": {"order": [upstream], "allow_fallbacks": False}}


def _lookup_key(env_names: Sequence[str]) -> Tuple[Optional[str], Optional[str]]:
    for name in env_names:
        value = os.environ.get(name)
        if value and value.strip():
            return value.strip(), name
    return None, None


def resolve_provider(
    *,
    provider: Optional[str],
    model: str,
    api_key_env: Optional[str] = None,
    base_url: Optional[str] = None,
    extra_headers: Optional[Mapping[str, str]] = None,
    purpose: str = "LLM",
) -> ResolvedProvider:
    """Resolve settings + provider defaults into a ready-to-use configuration.

    Raises ValueError naming the environment variables that were tried when no
    credential is found, so a misconfigured provider fails with an actionable
    message instead of a 401 from the wire.
    """
    spec = get_provider_spec(provider)
    env_names = (api_key_env,) if api_key_env else spec.api_key_envs
    api_key, found_env = _lookup_key(env_names)
    if not api_key:
        tried = " or ".join(env_names)
        raise ValueError(
            f"{purpose} API key not set for provider '{spec.name}'. "
            f"Set environment variable: {tried}"
        )
    return ResolvedProvider(
        spec=spec,
        base_url=base_url or spec.base_url,
        api_key=api_key,
        api_key_env=found_env or env_names[0],
        model=namespace_model(spec, model),
        extra_headers={**dict(spec.extra_headers), **dict(extra_headers or {})},
    )
