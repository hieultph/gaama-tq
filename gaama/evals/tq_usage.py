"""GAAMA-TQ: read accumulated API token usage from an SDK, for cost logging.

The adapters count tokens per call (``usage_snapshot()``); this module only
reaches them through the SDK and prices them. Prices are list prices used for
an *estimate*; the provider's billing page is the source of truth.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

# USD per token, list prices checked on OpenRouter on 2026-12-22/23.
PRICES = {
    "gpt-4o-mini": {"in": 0.15e-6, "out": 0.60e-6},
    "gpt-4o-2024-08-06": {"in": 2.50e-6, "out": 10.0e-6},
    "gpt-4o": {"in": 2.50e-6, "out": 10.0e-6},
    "text-embedding-3-small": {"in": 0.02e-6, "out": 0.0},
}


def _bare(model: str) -> str:
    return model.split("/", 1)[1] if "/" in model else model


def llm_cost(usage: Optional[Dict[str, Any]], model: str) -> Optional[float]:
    if not usage:
        return None
    p = PRICES.get(_bare(model))
    if p is None:
        return None
    return round(usage.get("prompt_tokens", 0) * p["in"] + usage.get("completion_tokens", 0) * p["out"], 6)


def sdk_usage(sdk, llm_model: str, embedding_model: str) -> Dict[str, Any]:
    """Snapshot of LLM + embedding usage of an SDK built by create_default_sdk."""
    orch = getattr(sdk, "_orchestrator", None)
    llm = getattr(getattr(orch, "_extractor", None), "_llm", None)
    emb = getattr(orch, "_embedder", None)
    out: Dict[str, Any] = {"llm_model": llm_model, "embedding_model": embedding_model}
    out["llm"] = llm.usage_snapshot() if hasattr(llm, "usage_snapshot") else None
    out["embedding"] = emb.usage_snapshot() if hasattr(emb, "usage_snapshot") else None
    out["llm_cost_usd_est"] = llm_cost(out["llm"], llm_model)
    out["embedding_cost_usd_est"] = llm_cost(out["embedding"], embedding_model)
    return out


def diff_usage(after: Dict[str, Any], before: Dict[str, Any]) -> Dict[str, Any]:
    """after - before for the numeric counters (per-sample usage on a shared SDK)."""
    def d(a, b):
        if not a:
            return a
        b = b or {}
        return {k: (v - b.get(k, 0)) if isinstance(v, (int, float)) else v for k, v in a.items()}
    out = dict(after)
    out["llm"] = d(after.get("llm"), before.get("llm"))
    out["embedding"] = d(after.get("embedding"), before.get("embedding"))
    out["llm_cost_usd_est"] = llm_cost(out["llm"], after["llm_model"])
    out["embedding_cost_usd_est"] = llm_cost(out["embedding"], after["embedding_model"])
    return out
