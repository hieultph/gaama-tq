"""Parity shim: OpenAI text-embedding-3-small encoder for MAGMA.

MAGMA's `--embedding-model openai` path imports `memory.openai_encoder`, which
does NOT exist upstream (the import fails and MAGMA silently falls back to
local MiniLM). To run MAGMA under GAAMA's embedding setting (text-embedding-
3-small) for the controlled comparison, copy this file to
`<MAGMA_repo>/memory/openai_encoder.py`. It matches the interface MAGMA's
vector_db.py expects: OpenAIVectorEncoder(model_name).{encode, encode_batch,
dimension}.

This is an INTEGRATION shim (adds the missing OpenAI encoder), not a change to
MAGMA's retrieval/graph logic. Only used for parity variant (A); the as-shipped
MiniLM variant does not need it.
"""
from __future__ import annotations

import os
from typing import List

import numpy as np

_DIM = {"text-embedding-3-small": 1536, "text-embedding-3-large": 3072}


class OpenAIVectorEncoder:
    def __init__(self, model_name: str = "text-embedding-3-small") -> None:
        from openai import OpenAI
        self.model_name = model_name
        self.dimension = _DIM.get(model_name, 1536)
        self._client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    def _embed(self, texts: List[str]) -> np.ndarray:
        # OpenAI embeddings API caps batch size; chunk defensively.
        out: List[List[float]] = []
        B = 256
        for i in range(0, len(texts), B):
            chunk = [t if t and t.strip() else " " for t in texts[i:i + B]]
            resp = self._client.embeddings.create(model=self.model_name, input=chunk)
            out.extend(d.embedding for d in resp.data)
        return np.asarray(out, dtype=np.float32)

    def encode(self, texts):
        single = isinstance(texts, str)
        arr = self._embed([texts] if single else list(texts))
        return arr[0] if single else arr

    def encode_batch(self, texts: List[str]) -> np.ndarray:
        return self._embed(list(texts))
