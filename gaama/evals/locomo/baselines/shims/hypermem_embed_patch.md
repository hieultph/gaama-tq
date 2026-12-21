# HyperMem parity shim — use OpenAI `text-embedding-3-small` instead of local Qwen3-4B

For the controlled comparison (variant A), HyperMem must embed with GAAMA's
`text-embedding-3-small`. HyperMem's `EmbeddingProvider` is hard-wired to a
keyless local vLLM Qwen3 server, so two minimal edits are needed. These change
ONLY the embedding backend — not the hypergraph construction or the coarse-to-
fine retrieval logic — so they are integration shims, not method changes.

## Edit 1 — relax the model-name guard
`hypermem/llm/embedding_provider.py` (~line 55):
```python
# BEFORE
if 'Qwen3' not in self.model_name:
    raise ValueError(...)
# AFTER  (allow OpenAI models)
if 'Qwen3' not in self.model_name and 'text-embedding' not in self.model_name:
    raise ValueError(...)
```

## Edit 2 — send the Authorization header when hitting api.openai.com
`hypermem/llm/embedding_provider.py` `embed()` `session.post(...)` (~line 62):
```python
headers = {}
if 'openai.com' in self.base_url:
    headers['Authorization'] = f"Bearer {os.environ['OPENAI_API_KEY']}"
resp = self.session.post(self.base_url, json={"input": texts, "model": self.model_name}, headers=headers)
```

## Config overrides (set in `hypermem/config.py` or via the runner before stages 1–4)
```python
cfg.llm_config["openai"]["model"]    = "gpt-4o-mini"
cfg.llm_config["openai"]["base_url"] = "https://api.openai.com/v1"          # not OpenRouter
cfg.llm_config["openai"]["api_key"]  = os.environ["OPENAI_API_KEY"]
cfg.embedding_config["model_name"]   = "text-embedding-3-small"
cfg.embedding_config["base_url"]     = "https://api.openai.com/v1/embeddings"
cfg.judge_llm_config["model"]        = "gpt-4o-mini"   # (unused; we bypass stage 6)
# keep shipped defaults: rerank_type="fix", use_reranker=False, output_type="011"
```

## Critical: rebuild indices with the same embedder
The dense index (stage 3) stores raw embedding vectors on disk. The query-time
embedder MUST equal the index-build embedder, so run stage 3 AFTER these edits
(the runner does stages 1→3 fresh). Do not mix a Qwen3-built index with OpenAI
query embeddings.

## Cheaper first-pass alternative (no embedding server, no OpenAI embeddings)
Set `cfg.retrieval_config`/`retrieval_type = "keyword"` for a BM25-only run.
This needs no embedding backend at all, but it is NOT faithful to HyperMem's
hybrid lexical-semantic design — use only as a sanity pass, not the reported
number.
