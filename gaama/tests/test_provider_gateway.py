"""Unit tests for the LLM/embedding provider gateway (offline, no API calls).

Targets the ``gaama`` package (where the gateway lives), so the repo root is
put on sys.path here — the shared pytest config only wires up ``sdk``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]  # tests/unit/x.py -> repo root
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from gaama.adapters.embedding_factory import create_embedding_adapter
from gaama.adapters.llm_factory import create_llm_adapter, register_llm_adapter
from gaama.adapters.openai_embedding import OpenAICompatibleEmbeddingAdapter
from gaama.adapters.openai_llm import (
    OpenAICompatibleLLMAdapter,
    OpenAILLMAdapter,
)
from gaama.adapters.providers import (
    ProviderSpec,
    get_provider_spec,
    namespace_model,
    register_provider,
    resolve_provider,
    supported_providers,
)
from gaama.config.settings import EmbeddingSettings, LLMSettings


@pytest.fixture(autouse=True)
def _clear_keys(monkeypatch):
    """No ambient credentials: every test states the env it depends on."""
    for var in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "CUSTOM_KEY"):
        monkeypatch.delenv(var, raising=False)


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------

def test_both_providers_registered():
    assert supported_providers() == ["openai", "openrouter"]


def test_provider_lookup_is_case_insensitive_and_defaults_to_openai():
    assert get_provider_spec("OpenRouter").name == "openrouter"
    assert get_provider_spec(None).name == "openai"
    assert get_provider_spec("").name == "openai"


def test_unknown_provider_names_the_supported_ones():
    with pytest.raises(ValueError, match="Unknown provider.*openai, openrouter"):
        get_provider_spec("nope")


def test_factory_rejects_unknown_provider_at_construction():
    # Typos must fail at build time, not at the first request hours into a run.
    with pytest.raises(ValueError, match="Unknown provider"):
        create_llm_adapter(LLMSettings(provider="nope", model="gpt-4o-mini"))


# --------------------------------------------------------------------------
# Resolution: provider defaults, explicit overrides
# --------------------------------------------------------------------------

def test_openai_resolution_is_unchanged_by_the_gateway(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    r = resolve_provider(provider="openai", model="gpt-4o-mini")
    assert r.api_key == "sk-openai"
    assert r.api_key_env == "OPENAI_API_KEY"
    assert r.base_url is None                 # openai SDK default
    assert r.model == "gpt-4o-mini"           # no namespacing
    assert r.client_kwargs() == {"api_key": "sk-openai"}


def test_openrouter_defaults(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-x")
    r = resolve_provider(provider="openrouter", model="gpt-4o-mini")
    assert r.api_key == "sk-or-v1-x"
    assert r.base_url == "https://openrouter.ai/api/v1"
    assert r.model == "openai/gpt-4o-mini"    # bare id gets the vendor prefix
    kwargs = r.client_kwargs()
    assert kwargs["base_url"] == "https://openrouter.ai/api/v1"
    assert kwargs["default_headers"]["X-Title"] == "GAAMA"


def test_openrouter_does_not_fall_back_to_the_openai_key(monkeypatch):
    # Spending an OpenAI key against the OpenRouter endpoint would 401 with a
    # confusing message; fail early and name the variable instead.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        resolve_provider(provider="openrouter", model="gpt-4o-mini")


def test_explicit_settings_beat_provider_defaults(monkeypatch):
    monkeypatch.setenv("CUSTOM_KEY", "sk-custom")
    r = resolve_provider(
        provider="openrouter",
        model="gpt-4o-mini",
        api_key_env="CUSTOM_KEY",
        base_url="https://proxy.internal/v1",
        extra_headers={"X-Title": "override", "X-Run": "42"},
    )
    assert r.api_key == "sk-custom"
    assert r.base_url == "https://proxy.internal/v1"
    assert r.extra_headers["X-Title"] == "override"   # caller wins
    assert r.extra_headers["HTTP-Referer"]            # spec default survives
    assert r.extra_headers["X-Run"] == "42"


def test_missing_key_names_the_variable_it_tried():
    with pytest.raises(ValueError, match="LLM API key not set.*OPENAI_API_KEY"):
        resolve_provider(provider="openai", model="gpt-4o-mini", purpose="LLM")


def test_blank_key_counts_as_missing(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "   ")
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        resolve_provider(provider="openai", model="gpt-4o-mini")


# --------------------------------------------------------------------------
# Model namespacing
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "provider, model, expected",
    [
        ("openai", "gpt-4o-mini", "gpt-4o-mini"),
        ("openai", "openai/gpt-4o-mini", "openai/gpt-4o-mini"),
        ("openrouter", "gpt-4o-mini", "openai/gpt-4o-mini"),
        ("openrouter", "text-embedding-3-small", "openai/text-embedding-3-small"),
        # Already-qualified ids route to their own vendor, untouched.
        ("openrouter", "anthropic/claude-sonnet-4", "anthropic/claude-sonnet-4"),
        ("openrouter", "meta-llama/llama-3.1-70b", "meta-llama/llama-3.1-70b"),
    ],
)
def test_namespace_model(provider, model, expected):
    assert namespace_model(get_provider_spec(provider), model) == expected


def test_per_call_model_override_is_namespaced_too(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-x")
    r = resolve_provider(provider="openrouter", model="gpt-4o-mini")
    assert r.model_for("gpt-4o") == "openai/gpt-4o"            # judge-model override
    assert r.model_for(None) == "openai/gpt-4o-mini"           # falls back to default
    assert r.model_for("anthropic/claude-sonnet-4") == "anthropic/claude-sonnet-4"


# --------------------------------------------------------------------------
# Adapters built by the factories
# --------------------------------------------------------------------------

def test_llm_factory_returns_openai_wire_adapter_for_both_providers():
    for provider in ("openai", "openrouter"):
        adapter = create_llm_adapter(LLMSettings(provider=provider, model="gpt-4o-mini"))
        assert isinstance(adapter, OpenAICompatibleLLMAdapter)


def test_legacy_alias_is_the_same_class():
    assert OpenAILLMAdapter is OpenAICompatibleLLMAdapter


def test_construction_touches_no_credentials():
    # Resolution is lazy, so an adapter can be built in a test or a dry run
    # with no key present; only the first request needs one.
    adapter = create_llm_adapter(LLMSettings(provider="openrouter", model="gpt-4o-mini"))
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        adapter.provider


def test_adapter_reports_its_provider(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-x")
    adapter = create_llm_adapter(LLMSettings(provider="openrouter", model="gpt-4o-mini"))
    assert adapter.provider == "openrouter"


def test_embedding_factory_routes_independently_of_chat(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    emb = create_embedding_adapter(
        EmbeddingSettings(model="text-embedding-3-small", provider="openai")
    )
    assert isinstance(emb, OpenAICompatibleEmbeddingAdapter)
    assert emb._resolve().model == "text-embedding-3-small"


def test_embedding_factory_namespaces_for_openrouter(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-x")
    emb = create_embedding_adapter(
        EmbeddingSettings(model="text-embedding-3-small", provider="openrouter")
    )
    assert emb._resolve().model == "openai/text-embedding-3-small"


def test_embedding_factory_refuses_a_chat_only_provider():
    register_provider(ProviderSpec(
        name="_chatonly_test",
        base_url="https://example.invalid/v1",
        api_key_envs=("CUSTOM_KEY",),
        supports_embeddings=False,
    ))
    try:
        with pytest.raises(ValueError, match="does not serve embeddings"):
            create_embedding_adapter(EmbeddingSettings(provider="_chatonly_test"))
    finally:
        from gaama.adapters import providers as _p
        _p._REGISTRY.pop("_chatonly_test", None)


def test_custom_adapter_override_wins():
    sentinel = object()
    register_llm_adapter("openrouter", lambda settings: sentinel)
    try:
        got = create_llm_adapter(LLMSettings(provider="openrouter", model="gpt-4o-mini"))
        assert got is sentinel
    finally:
        from gaama.adapters import llm_factory as _f
        _f._ADAPTER_OVERRIDES.pop("openrouter", None)


# --------------------------------------------------------------------------
# Back-compat: settings that predate the gateway
# --------------------------------------------------------------------------

def test_legacy_settings_still_resolve(monkeypatch):
    # The shape every eval in the repo passes today.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    llm = LLMSettings(
        provider="openai", model="gpt-4o-mini",
        api_key_env="OPENAI_API_KEY", max_tokens=16000,
    )
    adapter = create_llm_adapter(llm)
    r = adapter._resolve()
    assert (r.model, r.base_url, r.api_key) == ("gpt-4o-mini", None, "sk-openai")

    emb = EmbeddingSettings(model="text-embedding-3-small", api_key_env="OPENAI_API_KEY")
    assert emb.provider == "openai"
    assert create_embedding_adapter(emb)._resolve().model == "text-embedding-3-small"
