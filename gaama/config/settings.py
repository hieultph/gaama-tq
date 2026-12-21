from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional


@dataclass
class StorageSettings:
    sqlite_path: Path
    blob_root: Path


@dataclass
class LLMSettings:
    """Configuration for LLM adapter. Provider-agnostic; the gateway resolves
    unset fields from the provider registry (``gaama.adapters.providers``).

    ``api_key_env`` and ``base_url`` left as None take the provider's defaults
    (openai -> OPENAI_API_KEY; openrouter -> OPENROUTER_API_KEY + its endpoint).
    Setting either one explicitly always wins.
    """
    provider: str = "openai"
    model: str = "gpt-5.1"
    api_key_env: Optional[str] = None
    base_url: Optional[str] = None
    max_tokens: int = 2048
    extra_headers: Dict[str, str] = field(default_factory=dict)


@dataclass
class EmbeddingSettings:
    """Configuration for embedding adapter (e.g. OpenAI text-embedding).

    Carries its own ``provider`` so embeddings can be routed independently of
    chat — e.g. chat through OpenRouter while embeddings stay on OpenAI.
    """
    model: str = "text-embedding-3-large"
    provider: str = "openai"
    api_key_env: Optional[str] = None
    base_url: Optional[str] = None
    extra_headers: Dict[str, str] = field(default_factory=dict)


@dataclass
class SDKSettings:
    storage: StorageSettings
    llm: LLMSettings | None = None
    embedding: EmbeddingSettings | None = None
