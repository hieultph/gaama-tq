"""Paper-faithful A-Mem backend for MemoryArena validation.

The user-facing agiresearch/A-mem package currently omits the metadata-analysis
call from add_note(). The authors' paper-reproduction repository retains that
behavior, so this adapter loads its memory_layer.py by absolute path and pins
the resolved source in every run manifest.
"""
from __future__ import annotations

import importlib.util
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[3]
AMEM_PAPER_ROOT = (_REPO_ROOT / "third_party" / "amem_paper").resolve()
AMEM_MODULE_PATH = (AMEM_PAPER_ROOT / "memory_layer.py").resolve()

if not AMEM_MODULE_PATH.exists():
    raise ImportError(f"A-Mem paper source not found: {AMEM_MODULE_PATH}")

_spec = importlib.util.spec_from_file_location("amem_paper_memory_layer", AMEM_MODULE_PATH)
if _spec is None or _spec.loader is None:
    raise ImportError(f"Could not load A-Mem paper source: {AMEM_MODULE_PATH}")
amem_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(amem_module)

_resolved_module = Path(amem_module.__file__).resolve()
assert _resolved_module.is_relative_to(AMEM_PAPER_ROOT), (
    f"Wrong A-Mem implementation loaded: {_resolved_module}"
)

# Upstream memory_layer.py uses re.sub in metadata parsing but omits import re.
# Supplying the missing module restores the intended parser without editing the
# pinned third-party source.
amem_module.re = re

_MEM0_DIR = _HERE.parent / "mem0_validation"
if str(_MEM0_DIR) not in os.sys.path:
    os.sys.path.insert(0, str(_MEM0_DIR))
from mem0_backend import CheckpointedRunMixin, wordcap  # noqa: E402

AMEM_SOURCE = "WujiangXu/AgenticMemory"
AMEM_SOURCE_PATH = str(_resolved_module)
AMEM_DEFAULT_ENCODER = "all-MiniLM-L6-v2"
AMEM_DEFAULT_K = 5
AMEM_DEFAULT_EVO_THRESHOLD = 100


def make_memory(
    llm_model: str = "gpt-4o-mini",
    encoder: str = AMEM_DEFAULT_ENCODER,
    evo_threshold: int = AMEM_DEFAULT_EVO_THRESHOLD,
):
    """Construct the paper implementation with the benchmark's temp=0 policy."""
    memory = amem_module.AgenticMemorySystem(
        model_name=encoder,
        llm_backend="openai",
        llm_model=llm_model,
        evo_threshold=evo_threshold,
        api_key=os.environ.get("OPENAI_API_KEY"),
    )

    original = memory.llm_controller.llm.get_completion

    def completion_temp_zero(prompt, response_format, temperature=0.0):
        return original(prompt, response_format=response_format, temperature=0.0)

    memory.llm_controller.llm.get_completion = completion_temp_zero
    memory._amem_eval_config = (llm_model, encoder, evo_threshold)
    return memory


_tls = threading.local()


def get_thread_memory(
    llm_model: str = "gpt-4o-mini",
    encoder: str = AMEM_DEFAULT_ENCODER,
    evo_threshold: int = AMEM_DEFAULT_EVO_THRESHOLD,
):
    """Return one paper A-Mem instance per worker thread."""
    config = (llm_model, encoder, evo_threshold)
    memory = getattr(_tls, "memory", None)
    if memory is None or getattr(memory, "_amem_eval_config", None) != config:
        memory = make_memory(llm_model, encoder, evo_threshold)
        _tls.memory = memory
    return memory


def amem_reset(memory) -> None:
    """Reset one worker's in-memory store while retaining its loaded encoder."""
    memory.memories.clear()
    memory.evo_cnt = 0
    retriever = memory.retriever
    retriever.corpus = []
    retriever.embeddings = None
    retriever.document_ids = {}


def _note_state(note) -> tuple:
    return (
        note.context,
        tuple(note.tags or []),
        tuple(note.links or []),
        tuple(note.keywords or []),
    )


def amem_add(memory, content: str, timestamp: str) -> Tuple[Dict[str, Any], float]:
    """Add one note and return a compact evolution trace plus latency."""
    before = {mid: _note_state(note) for mid, note in memory.memories.items()}
    evo_before = memory.evo_cnt
    t0 = time.time()
    note_id = memory.add_note(content, time=timestamp)
    latency = time.time() - t0
    note = memory.memories[note_id]
    changed_neighbors = [
        mid for mid, state in before.items()
        if mid in memory.memories and _note_state(memory.memories[mid]) != state
    ]
    return {
        "created_id": note_id,
        "evolved": memory.evo_cnt > evo_before,
        "changed_neighbor_ids": changed_neighbors,
        "links_added": list(note.links or []),
        "keywords": list(note.keywords or []),
        "context": note.context,
        "tags": list(note.tags or []),
    }, latency


def _hit(note, index: int, *, is_neighbor: bool) -> Dict[str, Any]:
    return {
        "id": note.id,
        "index": int(index),
        "content": note.content,
        "context": note.context,
        "keywords": list(note.keywords or []),
        "tags": list(note.tags or []),
        "timestamp": note.timestamp,
        "is_neighbor": is_neighbor,
        "score": None,
    }


def amem_search(memory, query: str, k: int = AMEM_DEFAULT_K) -> Tuple[List[Dict[str, Any]], float]:
    """Run the paper's MiniLM retrieval and expand evolved links."""
    t0 = time.time()
    if not memory.memories:
        return [], time.time() - t0

    notes = list(memory.memories.values())
    indices = [int(i) for i in memory.retriever.search(query, k)]
    hits: List[Dict[str, Any]] = []
    for index in indices:
        if not 0 <= index < len(notes):
            continue
        note = notes[index]
        hits.append(_hit(note, index, is_neighbor=False))
        linked = 0
        for neighbor_index in note.links or []:
            if not isinstance(neighbor_index, int) or not 0 <= neighbor_index < len(notes):
                continue
            hits.append(_hit(notes[neighbor_index], neighbor_index, is_neighbor=True))
            linked += 1
            if linked >= k:
                break
    return hits, time.time() - t0


def format_notes(hits: List[Dict[str, Any]]) -> str:
    """Render notes in the paper implementation's raw retrieval format."""
    lines = []
    for hit in hits:
        lines.append(
            f"talk start time:{hit['timestamp']}\t"
            f"memory content: {hit['content']}\t"
            f"memory context: {hit['context']}\t"
            f"memory keywords: {hit['keywords']}\t"
            f"memory tags: {hit['tags']}"
        )
    return "\n".join(lines)


class AmemCheckpointedRunMixin(CheckpointedRunMixin):
    """Use the shared crash-safe runner with an A-Mem reset per entry."""

    backend_label = "A-Mem"

    def _run_entry_clean(self, entry: dict) -> List[Dict[str, Any]]:
        memory = get_thread_memory(self.amem_llm_model, self.encoder, self.evo_threshold)
        amem_reset(memory)
        return self.evaluate_entry(entry)


__all__ = [
    "AMEM_DEFAULT_ENCODER",
    "AMEM_DEFAULT_EVO_THRESHOLD",
    "AMEM_DEFAULT_K",
    "AMEM_MODULE_PATH",
    "AMEM_PAPER_ROOT",
    "AMEM_SOURCE",
    "AMEM_SOURCE_PATH",
    "AmemCheckpointedRunMixin",
    "amem_add",
    "amem_reset",
    "amem_search",
    "format_notes",
    "get_thread_memory",
    "wordcap",
]
