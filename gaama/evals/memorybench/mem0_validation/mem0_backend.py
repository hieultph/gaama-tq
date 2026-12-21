"""
Shared mem0 backend for MemoryArena validation runners.
=======================================================
Wraps mem0ai 2.0.15 with the *exact* config used by the repo's LoCoMo mem0
baseline (gaama/evals/locomo/luna_run/run_mem0_luna.py): OpenAI gpt-4o-mini
extractor (temp 0), text-embedding-3-small embedder, on-disk Chroma vector
store. No graph store. This is the only mem0 config in the repo, so it is our
best reconstruction of the (un-archived) config behind the paper's Mem0 row.

Key mem0 2.0.15 gotchas handled here:
  * search fan-out param is `top_k`, NOT `limit` (limit is silently ignored).
  * filters must carry user_id/agent_id/run_id (top-level user_id is rejected).
  * add/search may return {"results":[...]} (v1.1) or a bare list — handle both.
"""
from __future__ import annotations

import json
import logging
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import openai

logger = logging.getLogger(__name__)

# gpt-4o-mini + text-embedding-3-small pricing, USD per 1M tokens
# (matches gaama/evals/locomo/entity_ablation/measure_mem0.py)
P_IN, P_OUT, P_EMB = 0.15, 0.60, 0.02

# Retry transient throughput/connection errors so a low-TPM account throttles
# instead of failing entries. Single choke point: mem0's extraction/search calls
# AND our answer+judge calls all route through the monkeypatched wrappers below,
# so one retry here hardens the whole pipeline (mem0 never sees the 429).
_RETRYABLE = (
    openai.RateLimitError,
    openai.APITimeoutError,
    openai.APIConnectionError,
    openai.InternalServerError,
)


def _call_with_retry(fn, *args, **kwargs):
    delay = 1.5
    for attempt in range(10):
        try:
            return fn(*args, **kwargs)
        except _RETRYABLE:
            if attempt == 9:
                raise
            time.sleep(delay + random.uniform(0.0, delay))
            delay = min(delay * 2, 45.0)


def make_memory(
    store_path: Path,
    llm_model: str = "gpt-4o-mini",
    embed_model: str = "text-embedding-3-small",
    collection: str = "mem0_memarena",
):
    """Build a mem0 Memory over a dedicated on-disk Chroma store."""
    from mem0 import Memory  # imported lazily so the module loads without mem0

    store_path.mkdir(parents=True, exist_ok=True)
    cfg = {
        "llm": {"provider": "openai", "config": {"model": llm_model, "temperature": 0}},
        "embedder": {"provider": "openai", "config": {"model": embed_model}},
        "vector_store": {
            "provider": "chroma",
            "config": {"collection_name": collection, "path": str(store_path)},
        },
    }
    return Memory.from_config(cfg)


def _unwrap(res):
    """mem0 may return {'results': [...]} or a bare list."""
    if isinstance(res, dict):
        return res.get("results") or []
    return res or []


def mem0_add(
    mem, user_scope: str, user_msg: str, assistant_msg: str, infer: bool = True,
) -> Tuple[List[Dict[str, Any]], float]:
    """Write one (user question -> assistant answer) turn pair into mem0.

    infer=True runs mem0's LLM extraction/update pipeline (the canonical
    "incremental extraction" the paper credits). Returns (ops, latency_s)
    where ops is a slimmed list of the ADD/UPDATE/DELETE events mem0 performed.
    """
    msgs = [
        {"role": "user", "content": user_msg},
        {"role": "assistant", "content": assistant_msg},
    ]
    t0 = time.time()
    res = mem.add(msgs, user_id=user_scope, infer=infer)
    dt = time.time() - t0
    ops = []
    for it in _unwrap(res):
        if isinstance(it, dict):
            ops.append({
                "event": it.get("event"),
                "id": it.get("id"),
                "memory": it.get("memory") or it.get("text"),
            })
    return ops, dt


def mem0_search(
    mem, user_scope: str, query: str, top_k: int = 50,
) -> Tuple[List[Dict[str, Any]], float]:
    """Retrieve up to top_k memories for `query`, scoped to this entry.

    Returns (hits, latency_s); hits are rank-ordered dicts with memory/score/id.
    Uses top_k (NOT limit) per mem0 2.0.15.
    """
    t0 = time.time()
    res = mem.search(query, filters={"user_id": user_scope}, top_k=top_k)
    dt = time.time() - t0
    hits = []
    for it in _unwrap(res):
        if isinstance(it, dict):
            hits.append({
                "memory": it.get("memory") or it.get("text") or "",
                "score": it.get("score"),
                "id": it.get("id"),
            })
    return hits, dt


def wordcap(text: str, max_words: int) -> str:
    """Cap text to max_words to enforce the paper's 1000-word context budget."""
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words])


def format_hits(hits: List[Dict[str, Any]]) -> str:
    """Render rank-ordered mem0 hits as a bullet block (rank preserved)."""
    return "\n".join(f"- {h['memory']}" for h in hits if h.get("memory"))


def mem0_reset(mem, user_scope: str) -> None:
    """Delete every memory under this scope.

    Called before (re-)running an entry so a retry after a crash starts from an
    empty store — thread idents (and thus on-disk Chroma store paths) can be
    reused across processes, so a resumed run may reopen a store holding the
    crashed run's partial memories for this scope.
    """
    try:
        mem.delete_all(user_id=user_scope)
        return
    except Exception as e:
        logger.warning("delete_all failed for %s (%s); falling back to per-id delete", user_scope, e)
    try:
        for it in _unwrap(mem.get_all(filters={"user_id": user_scope}, top_k=100000)):
            if isinstance(it, dict) and it.get("id"):
                mem.delete(memory_id=it["id"])
    except Exception:
        logger.warning("per-id reset also failed for %s; retry may see stale memories", user_scope, exc_info=True)


_tls = threading.local()


def get_thread_memory(mem0_root: Path, llm_model: str = "gpt-4o-mini",
                      embed_model: str = "text-embedding-3-small"):
    """Return ONE mem0 Memory per worker thread, reused across all entries that
    thread handles, with per-entry isolation provided by user_id filtering.

    Rationale: creating a fresh Memory per entry leaks Chroma + OpenAI httpx
    handles (each Memory holds un-closed clients) → EMFILE 'Too many open files'
    after ~100 entries at workers>1. Binding to one Memory per thread caps live
    clients at #workers. Each thread gets its own on-disk store, so no two
    threads touch the same Chroma path concurrently; entries within a thread are
    isolated by user_id=entry_<id> (mem0 filters add/search by user_id)."""
    m = getattr(_tls, "mem", None)
    if m is None:
        store = mem0_root / f"thread_{threading.get_ident()}"
        m = make_memory(store, llm_model=llm_model, embed_model=embed_model, collection="memarena")
        _tls.mem = m
    return m


# ---------------------------------------------------------------------------
# Token / cost meter (monkeypatches the OpenAI v1 client at the class level,
# so it counts BOTH mem0's extraction calls and our answer+judge calls).
# Mirrors measure_mem0.py. Thread-safe via a lock. Best-effort: if the OpenAI
# internals differ, enabling raises and the caller should fall back to no meter.
# ---------------------------------------------------------------------------

class UsageMeter:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.in_tok = 0
        self.out_tok = 0
        self.emb_tok = 0
        self.chat_calls = 0
        self.emb_calls = 0
        self._C = None
        self._E = None
        self._orig_chat = None
        self._orig_emb = None

    def __enter__(self) -> "UsageMeter":
        from openai.resources.chat.completions import Completions
        from openai.resources.embeddings import Embeddings

        self._C, self._E = Completions, Embeddings
        self._orig_chat, self._orig_emb = Completions.create, Embeddings.create
        meter = self

        def chat_wrap(self2, *a, **k):
            resp = _call_with_retry(meter._orig_chat, self2, *a, **k)
            try:
                u = resp.usage
                with meter.lock:
                    meter.in_tok += getattr(u, "prompt_tokens", 0) or 0
                    meter.out_tok += getattr(u, "completion_tokens", 0) or 0
                    meter.chat_calls += 1
            except Exception:
                pass
            return resp

        def emb_wrap(self2, *a, **k):
            resp = _call_with_retry(meter._orig_emb, self2, *a, **k)
            try:
                u = resp.usage
                with meter.lock:
                    meter.emb_tok += getattr(u, "prompt_tokens", 0) or getattr(u, "total_tokens", 0) or 0
                    meter.emb_calls += 1
            except Exception:
                pass
            return resp

        Completions.create = chat_wrap
        Embeddings.create = emb_wrap
        return self

    def __exit__(self, *exc) -> None:
        if self._C is not None:
            self._C.create = self._orig_chat
        if self._E is not None:
            self._E.create = self._orig_emb

    def cost_usd(self) -> float:
        return (self.in_tok * P_IN + self.out_tok * P_OUT + self.emb_tok * P_EMB) / 1e6

    def summary(self) -> Dict[str, Any]:
        return {
            "chat_calls": self.chat_calls,
            "emb_calls": self.emb_calls,
            "in_tok": self.in_tok,
            "out_tok": self.out_tok,
            "emb_tok": self.emb_tok,
            "cost_usd": round(self.cost_usd(), 4),
            "note": "chat_calls = mem0 extraction + answer + judge (all OpenAI chat).",
        }


# ---------------------------------------------------------------------------
# Crash-safe run() with per-entry checkpointing.
# The task evaluators' run() only writes evaluation_log.jsonl at completion,
# so an interrupted multi-hour run loses everything (this killed the first
# Progressive Search run at 126/221). This mixin persists each entry the
# moment it finishes and skips completed entries on restart.
# ---------------------------------------------------------------------------

class CheckpointedRunMixin:
    """Mix in BEFORE the task's *SDKEval base to replace its run().

    - Each completed entry is appended to <output_dir>/checkpoint.jsonl
      (one line = {"entry_id", "rows"}) and fsync'd immediately.
    - On start, if checkpoint.jsonl exists the run RESUMES: checkpointed
      entries are skipped, cleanup() is NOT called (it would wipe the
      checkpoint and the mem0 stores). Delete the file or run with --fresh
      to start over.
    - Entries interrupted mid-flight get their mem0 scope wiped (mem0_reset)
      before the retry, so no duplicate memories leak in.
    - The final evaluation_log.jsonl (dataset order) is still written on
      completion, so aggregate_mem0.py works unchanged.
    - A failed entry is NOT checkpointed — the next run retries it.
    """

    checkpoint_name = "checkpoint.jsonl"
    backend_label = "Mem0"

    def _entry_key(self, entry: dict) -> str:
        return str(entry["id"])

    def _entry_scope(self, entry: dict) -> str:
        """Must mirror the scope used in evaluate_entry (override if different)."""
        return f"entry_{entry['id']}"

    def _run_entry_clean(self, entry: dict) -> List[Dict[str, Any]]:
        mem = get_thread_memory(self.mem0_root, self.mem0_llm_model, self.embed_model)
        mem0_reset(mem, self._entry_scope(entry))
        return self.evaluate_entry(entry)

    def run(self, dataset: List[dict]) -> List[Dict[str, Any]]:
        ckpt_path = self.output_dir / self.checkpoint_name
        done: Dict[str, List[Dict[str, Any]]] = {}
        if ckpt_path.exists():
            raw = ckpt_path.read_text(encoding="utf-8")
            for i, line in enumerate(raw.splitlines()):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    done[str(rec["entry_id"])] = rec["rows"]
                except Exception:
                    # a torn final line from a hard kill is expected; that entry re-runs
                    print(f"[resume] dropping corrupt checkpoint line {i + 1} (entry will re-run)", flush=True)
            if raw and not raw.endswith("\n"):
                # heal a torn final line so our appends don't concatenate onto it
                with ckpt_path.open("a", encoding="utf-8") as fh:
                    fh.write("\n")
            print(f"[resume] {len(done)} completed entries in {ckpt_path.name} — skipping them "
                  f"(use --fresh to start over)", flush=True)
        else:
            self.cleanup()
        self.output_dir.mkdir(parents=True, exist_ok=True)

        pending = [e for e in dataset if self._entry_key(e) not in done]
        workers = min(self.max_workers, max(1, len(pending)))
        n_total = len(dataset)
        print(f"\n{self.backend_label} Eval (checkpointed): {n_total} entries — {len(done)} done, "
              f"{len(pending)} pending — workers={workers}\n", flush=True)

        t0 = time.time()
        if pending:
            with ThreadPoolExecutor(max_workers=workers) as pool, \
                    ckpt_path.open("a", encoding="utf-8") as fh:
                futures = {pool.submit(self._run_entry_clean, e): self._entry_key(e) for e in pending}
                for fut in as_completed(futures):
                    eid = futures[fut]
                    try:
                        rows = fut.result()
                    except Exception:
                        logger.error("Failed: entry_%s", eid, exc_info=True)
                        print(f"ERROR: entry_{eid} failed — not checkpointed, next run retries it", flush=True)
                        continue
                    fh.write(json.dumps({"entry_id": eid, "rows": rows}, ensure_ascii=False) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
                    done[eid] = rows
                    avg_r = sum(r.get("reward", 0.0) for r in rows) / max(1, len(rows))
                    print(f"[done {len(done)}/{n_total}] entry_{eid}: avg_reward={avg_r:.3f}", flush=True)

        all_results: List[Dict[str, Any]] = []
        for e in dataset:
            all_results.extend(done.get(self._entry_key(e), []))
        elapsed = time.time() - t0
        print(f"\n{self.backend_label} Eval done: {len(done)}/{n_total} entries, {len(all_results)} rows in {elapsed:.1f}s", flush=True)
        if len(done) < n_total:
            print(f"INCOMPLETE: {n_total - len(done)} entries missing — re-run the same command to finish them.", flush=True)

        if all_results:
            log_path = self.output_dir / "evaluation_log.jsonl"
            with open(log_path, "w", encoding="utf-8") as f:
                for r in all_results:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"Results saved to {log_path}", flush=True)
        return all_results
