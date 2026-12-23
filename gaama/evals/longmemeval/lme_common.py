"""GAAMA-TQ: shared helpers for the LongMemEval runners.

Not part of upstream GAAMA. Mirrors evals/locomo/run_create_ltm.py so that a
LongMemEval haystack is ingested exactly the way a LoCoMo conversation is:
one TraceEvent per turn, content "[<session date>] <role>: <text>", turns 30 s
apart, chunked by GAAMA's own word-count chunker (max_tokens_per_chunk=500).

Each question gets its OWN memory database (one haystack = one isolated memory),
stored as <store>/<question_id>/memory.sqlite (+ blobs/, build_meta.json).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

_FILE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _FILE_DIR.parent.parent.parent  # gaama/evals/longmemeval -> repo root (so 'import gaama' works)
for p in (str(_REPO_ROOT), str(_FILE_DIR.parent), str(_FILE_DIR.parent / "locomo")):
    if p not in sys.path:
        sys.path.insert(0, p)

from gaama.core import TraceEvent  # noqa: E402

# Same models / provider switch / chunking as the LoCoMo reproduction.
from config import (  # noqa: E402  (evals/locomo/config.py)
    LLM_MODEL, EVAL_MODEL, EMBEDDING_MODEL, MAX_TOKENS_PER_CHUNK,
    LLM_PROVIDER, EMBEDDING_PROVIDER,
    PPR_BUDGET, PPR_WEIGHT, PPR_SIM_WEIGHT, PPR_EXPANSION_DEPTH, MAX_MEMORY_WORDS,
)

AGENT_ID = "agent-longmemeval"
USER_ID = "longmemeval"
DB_NAME = "memory.sqlite"
BUILD_META = "build_meta.json"

QUESTION_TYPES = [
    "single-session-user", "single-session-assistant", "single-session-preference",
    "multi-session", "knowledge-update", "temporal-reasoning",
]


def load_dataset(path: Path) -> List[Dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_ids(path: Path) -> List[str]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return d["question_ids"] if isinstance(d, dict) else list(d)


def is_abstention(qid: str) -> bool:
    return "_abs" in qid


def parse_lme_date(s: str) -> Optional[datetime]:
    """LongMemEval dates look like '2023/05/20 (Sat) 02:21'."""
    if not s:
        return None
    m = re.match(r"\s*(\d{4})/(\d{1,2})/(\d{1,2})(?:\s*\(\w+\))?\s*(\d{1,2}):(\d{2})", s)
    if not m:
        return None
    y, mo, d, h, mi = (int(x) for x in m.groups())
    return datetime(y, mo, d, h, mi)


def haystack_to_events(item: Dict[str, Any]) -> List[TraceEvent]:
    """All sessions of one question, in the dataset's (chronological) order."""
    events: List[TraceEvent] = []
    fallback = datetime(2023, 1, 1, 12, 0)
    sessions = item["haystack_sessions"]
    dates = item.get("haystack_dates") or [""] * len(sessions)
    sids = item.get("haystack_session_ids") or [str(i) for i in range(len(sessions))]
    for s_idx, (turns, date_str, sid) in enumerate(zip(sessions, dates, sids)):
        base = parse_lme_date(date_str) or (fallback + timedelta(hours=s_idx))
        n = 0
        for t_idx, turn in enumerate(turns):
            text = (turn.get("content") or "").strip()
            if not text:
                continue
            role = turn.get("role", "user")
            events.append(TraceEvent(
                event_id=f"s{s_idx}_t{t_idx}",
                event_type="message",
                actor=role,
                content=f"[{date_str}] {role}: {text}" if date_str else f"{role}: {text}",
                ts=base + timedelta(seconds=n * 30),
                metadata={"session_date": date_str or "", "session_id": str(sid)},
            ))
            n += 1
    return events


def estimate_chunks(events: List[TraceEvent], max_tokens_per_chunk: int = MAX_TOKENS_PER_CHUNK) -> int:
    """Replicates AgenticMemoryOrchestrator._events_to_token_bounded_chunks (word-count proxy)."""
    chunks, cur, cur_tok = 0, 0, 0
    for e in events:
        tok = max(1, len(((e.actor or "") + " " + (e.content or "")).split()))
        if cur_tok + tok > max_tokens_per_chunk and cur:
            chunks += 1
            cur, cur_tok = 0, 0
        cur += 1
        cur_tok += tok
    return chunks + (1 if cur else 0)


def make_sdk(db_dir: Path, llm_model: str = LLM_MODEL):
    from gaama.api import create_default_sdk
    from gaama.config.settings import SDKSettings, StorageSettings, LLMSettings, EmbeddingSettings
    db_dir.mkdir(parents=True, exist_ok=True)
    settings = SDKSettings(
        storage=StorageSettings(sqlite_path=db_dir / DB_NAME, blob_root=db_dir / "blobs"),
        llm=LLMSettings(provider=LLM_PROVIDER, model=llm_model, api_key_env=None, max_tokens=16000),
        embedding=EmbeddingSettings(model=EMBEDDING_MODEL, provider=EMBEDDING_PROVIDER, api_key_env=None),
    )
    return create_default_sdk(settings, agent_id=AGENT_ID)


def sqlite_copy(src: Path, dst: Path) -> None:
    """Copy a (possibly WAL-mode) SQLite DB safely via the backup API."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    if tmp.exists():
        tmp.unlink()
    s, d = sqlite3.connect(str(src)), sqlite3.connect(str(tmp))
    s.backup(d)
    s.close()
    d.close()
    os.replace(tmp, dst)


def db_counts(db_path: Path) -> Dict[str, int]:
    con = sqlite3.connect(str(db_path))
    try:
        out = {"nodes": con.execute("SELECT count(*) FROM nodes").fetchone()[0],
               "edges": con.execute("SELECT count(*) FROM edges").fetchone()[0]}
        try:
            for kind, n in con.execute("SELECT node_class, count(*) FROM nodes GROUP BY node_class"):
                out[f"nodes_{kind}"] = n
        except sqlite3.Error:
            pass
        return out
    finally:
        con.close()


def write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def copy_tree_fresh(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
