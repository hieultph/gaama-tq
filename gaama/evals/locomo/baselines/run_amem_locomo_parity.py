"""A-Mem paper implementation on LoCoMo under GAAMA's shared protocol."""
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import pickle
import re
import shutil
import subprocess
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_LOCOMO_DIR = _HERE.parent
_REPO_ROOT = _LOCOMO_DIR.parents[2]
_AMEM_ROOT = (_REPO_ROOT / "third_party" / "amem_paper").resolve()
_AMEM_SOURCE = (_AMEM_ROOT / "memory_layer.py").resolve()
sys.path.insert(0, str(_HERE))

import locomo_parity_common as common  # noqa: E402
from gaama.adapters.openai_embedding import OpenAIEmbeddingAdapter  # noqa: E402
from gaama.config.settings import EmbeddingSettings  # noqa: E402

AMEM_COMMIT = "0c8039f28fdcc08189a23c07a3437d9d2482f9c2"
EVOLUTION_NEIGHBORS = 5
EVOLUTION_THRESHOLD = 100
CATEGORY_K = {1: 40, 2: 40, 3: 50, 4: 50}
INDEX_IDENTITY = (
    f"locomo-turn-v2|amem={AMEM_COMMIT}|llm={common.LLM_MODEL}|"
    f"embedding={common.EMBEDDING_MODEL}|dated-speaker-content|evo={EVOLUTION_THRESHOLD}|"
    "k=40,40,50,50|native-query-keywords|captions=excluded"
)

_EMBED_TLS = threading.local()
_UPSTREAM_LOGGER = logging.getLogger("amem_upstream")


class _ModelDescriptor:
    def get_config_dict(self) -> dict:
        return {"model_name": common.EMBEDDING_MODEL}


class OpenAIParityRetriever:
    """A-Mem retriever surface backed by GAAMA's embedding model."""

    def __init__(self, model_name: str = common.EMBEDDING_MODEL):
        if model_name != common.EMBEDDING_MODEL:
            raise ValueError(f"A-Mem parity requires {common.EMBEDDING_MODEL}, got {model_name}")
        adapter = getattr(_EMBED_TLS, "adapter", None)
        if adapter is None:
            adapter = OpenAIEmbeddingAdapter(
                EmbeddingSettings(model=common.EMBEDDING_MODEL, api_key_env="OPENAI_API_KEY"),
                cache_size=50_000,
            )
            _EMBED_TLS.adapter = adapter
        self._adapter = adapter
        self.model = _ModelDescriptor()
        self.corpus: list[str] = []
        self.embeddings: np.ndarray | None = None
        self.document_ids: dict[str, int] = {}

    def add_documents(self, documents: list[str]) -> bool:
        documents = [document for document in documents if document and document.strip()]
        if not documents:
            return True
        vectors = np.asarray(self._adapter.embed_batch(documents), dtype=np.float32)
        start = len(self.corpus)
        self.corpus.extend(documents)
        self.embeddings = vectors if self.embeddings is None else np.vstack([self.embeddings, vectors])
        for offset, document in enumerate(documents):
            self.document_ids[document] = start + offset
        return True

    def search(self, query: str, k: int = 5) -> list[int]:
        if not self.corpus or self.embeddings is None:
            return []
        query_vector = np.asarray(self._adapter.embed(query), dtype=np.float32)
        if query_vector.size == 0:
            return []
        matrix = self.embeddings
        matrix_norms = np.linalg.norm(matrix, axis=1)
        query_norm = float(np.linalg.norm(query_vector))
        scores = matrix @ query_vector / np.maximum(matrix_norms * query_norm, 1e-12)
        count = min(int(k), len(self.corpus))
        return np.argsort(scores)[-count:][::-1].astype(int).tolist()


def _configure_upstream_log(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    _UPSTREAM_LOGGER.handlers.clear()
    _UPSTREAM_LOGGER.addHandler(handler)
    _UPSTREAM_LOGGER.setLevel(logging.INFO)
    _UPSTREAM_LOGGER.propagate = False


def _load_amem_module():
    name = "amem_paper_memory_layer_locomo_parity"
    if name in sys.modules:
        return sys.modules[name]
    # The paper file imports LiteLLM for its Ollama backend at module import
    # time. This evaluation uses only its OpenAI backend, so provide a guarded
    # placeholder when that optional package is absent.
    if importlib.util.find_spec("litellm") is None:
        shim = types.ModuleType("litellm")

        def unsupported_completion(*_args, **_kwargs):
            raise RuntimeError("LiteLLM backend is unavailable and not permitted in this run")

        shim.completion = unsupported_completion
        sys.modules["litellm"] = shim
    spec = importlib.util.spec_from_file_location(name, _AMEM_SOURCE)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load A-Mem source: {_AMEM_SOURCE}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    if Path(module.__file__).resolve() != _AMEM_SOURCE:
        raise RuntimeError(f"Wrong A-Mem implementation loaded: {module.__file__}")
    module.re = re
    module.SimpleEmbeddingRetriever = OpenAIParityRetriever
    module.print = lambda *args, **_kwargs: _UPSTREAM_LOGGER.info(" ".join(str(arg) for arg in args))
    return module


def _completion_with_retries(original):
    def complete(prompt, response_format, temperature=0.0):
        last_error = None
        for attempt in range(1, 4):
            try:
                return original(prompt, response_format=response_format, temperature=0.0)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                _UPSTREAM_LOGGER.warning("A-Mem LLM call attempt %d failed: %s", attempt, exc)
                if attempt < 3:
                    time.sleep(attempt)
        raise RuntimeError(f"A-Mem LLM call failed after retries: {last_error}")

    return complete


def _new_memory(amem_module):
    memory = amem_module.AgenticMemorySystem(
        model_name=common.EMBEDDING_MODEL,
        llm_backend="openai",
        llm_model=common.LLM_MODEL,
        evo_threshold=EVOLUTION_THRESHOLD,
        api_key=None,
    )
    memory.llm_controller.llm.get_completion = _completion_with_retries(
        memory.llm_controller.llm.get_completion
    )
    return memory


def _safe_remove(path: Path, run_dir: Path) -> None:
    resolved = path.resolve()
    if not resolved.is_relative_to(run_dir.resolve()):
        raise ValueError(f"Refusing to remove path outside run directory: {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)


def _checkpoint_payload(memory, next_session: int) -> dict:
    return {
        "index_identity": INDEX_IDENTITY,
        "next_session": next_session,
        "memories": memory.memories,
        "evo_cnt": memory.evo_cnt,
        "corpus": memory.retriever.corpus,
        "embeddings": memory.retriever.embeddings,
        "document_ids": memory.retriever.document_ids,
    }


def _write_checkpoint(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def _restore_checkpoint(memory, path: Path) -> int:
    with path.open("rb") as handle:
        state = pickle.load(handle)
    if state.get("index_identity") != INDEX_IDENTITY:
        raise RuntimeError(f"A-Mem checkpoint identity mismatch: {path}")
    memory.memories = state["memories"]
    memory.evo_cnt = int(state["evo_cnt"])
    memory.retriever.corpus = state["corpus"]
    memory.retriever.embeddings = state["embeddings"]
    memory.retriever.document_ids = state["document_ids"]
    return int(state["next_session"])


def _build_one(
    amem_module,
    sample: dict,
    store_root: Path,
    run_dir: Path,
    force: bool,
    max_sessions: int,
) -> dict:
    sample_id = sample["sample_id"]
    store = store_root / sample_id
    marker = store / "index_complete.json"
    checkpoint = store / "checkpoint.pkl"
    if marker.exists() and not force:
        saved = json.loads(marker.read_text(encoding="utf-8"))
        if saved.get("index_identity") != INDEX_IDENTITY:
            raise RuntimeError(f"Mismatched A-Mem store identity for {sample_id}")
        print(f"[{sample_id}] reusing completed A-Mem store", flush=True)
        return saved
    if force:
        _safe_remove(store, run_dir)
    store.mkdir(parents=True, exist_ok=True)
    memory = _new_memory(amem_module)
    start_session = _restore_checkpoint(memory, checkpoint) if checkpoint.exists() else 0
    sessions = common.sorted_sessions(sample)
    if max_sessions:
        sessions = sessions[:max_sessions]
    turns_added = len(memory.memories)
    started = time.time()
    with common.USAGE.scope(
        sample_id,
        chat_phase="construction_llm",
        embedding_phase="index_embeddings",
    ):
        for position in range(start_session, len(sessions)):
            _session_index, turns, date = sessions[position]
            for turn in turns:
                if not turn.get("text"):
                    continue
                note_id = memory.add_note(common.turn_content(turn, date), time=date)
                note = memory.memories[note_id]
                if not note.keywords or not note.tags or not str(note.context).strip() or note.context == "General":
                    raise RuntimeError(f"Invalid A-Mem note metadata for {sample_id} at session {position}")
                turns_added += 1
            _write_checkpoint(checkpoint, _checkpoint_payload(memory, position + 1))
            print(
                f"[{sample_id}] A-Mem build session {position + 1}/{len(sessions)} "
                f"notes={len(memory.memories)}",
                flush=True,
            )
    payload = {
        "sample_id": sample_id,
        "index_identity": INDEX_IDENTITY,
        "turns": len(memory.memories),
        "sessions": len(sessions),
        "evolutions": int(memory.evo_cnt),
        "seconds_this_process": round(time.time() - started, 3),
    }
    common.json_write(marker, payload)
    print(f"[{sample_id}] A-Mem build complete: {len(memory.memories)} notes", flush=True)
    return payload


def _load_memory(amem_module, store: Path):
    memory = _new_memory(amem_module)
    _restore_checkpoint(memory, store / "checkpoint.pkl")
    return memory


QUERY_KEYWORD_PROMPT = """Given the following question, generate several keywords, using 'cosmos' as the separator.

Question: {question}

Format your response as a JSON object with a "keywords" field containing the selected text.

Example response format:
{{"keywords": "keyword1, keyword2, keyword3"}}"""

QUERY_KEYWORD_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "response",
        "schema": {
            "type": "object",
            "properties": {"keywords": {"type": "string"}},
            "required": ["keywords"],
            "additionalProperties": False,
        },
        "strict": True,
    },
}


def _query_keywords(memory, question: str) -> str:
    raw = memory.llm_controller.llm.get_completion(
        QUERY_KEYWORD_PROMPT.format(question=question),
        response_format=QUERY_KEYWORD_SCHEMA,
        temperature=0.0,
    )
    parsed = json.loads(raw)
    keywords = str(parsed.get("keywords", "")).strip()
    if not keywords:
        raise RuntimeError("A-Mem query keyword generation returned empty output")
    return keywords


def _format_note(note) -> str:
    return (
        f"talk start time:{note.timestamp}\t"
        f"memory content: {note.content}\t"
        f"memory context: {note.context}\t"
        f"memory keywords: {note.keywords}\t"
        f"memory tags: {note.tags}"
    )


def _ranked_notes(memory, query: str, k: int) -> tuple[list[str], int, int]:
    notes = list(memory.memories.values())
    seed_indices = [int(index) for index in memory.retriever.search(query, k)]
    ranked = []
    invalid_links = 0
    for seed_index in seed_indices:
        if not 0 <= seed_index < len(notes):
            continue
        note = notes[seed_index]
        ranked.append(_format_note(note))
        for link_position, neighbor_index in enumerate(note.links or []):
            if isinstance(neighbor_index, int) and 0 <= neighbor_index < len(notes):
                ranked.append(_format_note(notes[neighbor_index]))
            else:
                invalid_links += 1
            # Reproduce the paper code's inclusive break (up to k+1 links).
            if link_position >= k:
                break
    return ranked, len(seed_indices), invalid_links


def _evaluate_one(memory, sample_id: str, question_idx: int, qa: dict) -> dict:
    category = int(qa["category"])
    k = CATEGORY_K[category]
    with common.USAGE.scope(
        sample_id,
        chat_phase="query_keyword_llm",
        embedding_phase="retrieval_embeddings",
    ):
        query = _query_keywords(memory, qa["question"])
        ranked, seeds, invalid_links = _ranked_notes(memory, query, k)
    with common.USAGE.scope(
        sample_id,
        chat_phase="answer_judge_llm",
        embedding_phase="unused_answer_embeddings",
    ):
        row = common.evaluate_ranked(sample_id, question_idx, qa, ranked)
    pack, _payload_words = common.trimmed_pack(ranked)
    row["amem_k"] = k
    row["amem_query_keywords"] = query
    row["amem_seed_hits"] = seeds
    row["amem_invalid_links"] = invalid_links
    row["retrieved_items_raw"] = len(ranked)
    row["retrieved_items_after_trim"] = len(pack.episodes)
    row["retrieved_words_raw"] = sum(len(text.split()) for text in ranked)
    row["retrieved_candidates"] = ranked
    return row


def _evaluate_sample(
    amem_module,
    sample: dict,
    store_root: Path,
    results_dir: Path,
    max_questions: int,
    eval_workers: int,
    force: bool,
) -> list[dict]:
    sample_id = sample["sample_id"]
    qa_rows = common.questions(sample, max_questions)
    output_path = results_dir / f"{sample_id}.jsonl"
    if output_path.exists() and not force:
        existing = common.reusable_audit_rows(results_dir, sample_id, len(qa_rows))
        if existing:
            print(f"[{sample_id}] reusing {len(existing)} evaluated rows", flush=True)
            return existing
    memory = _load_memory(amem_module, store_root / sample_id)
    rows = []
    started = time.time()
    with ThreadPoolExecutor(max_workers=min(eval_workers, len(qa_rows) or 1)) as pool:
        futures = {
            pool.submit(_evaluate_one, memory, sample_id, question_idx, qa): question_idx
            for question_idx, qa in qa_rows
        }
        for future in as_completed(futures):
            rows.append(future.result())
    rows.sort(key=lambda row: int(row["question_idx"]))
    validation = common.validate_results(rows, len(qa_rows))
    common.write_conversation_results(rows, results_dir, sample_id)
    reward = sum(float(row["reward"]) for row in rows) / max(1, len(rows))
    print(
        f"[{sample_id}] A-Mem n={len(rows)} reward={reward:.4f} eval={time.time() - started:.1f}s "
        f"payload_mean={validation['payload_words']['mean']:.1f}",
        flush=True,
    )
    return rows


def _assert_amem_commit() -> None:
    actual = subprocess.check_output(
        [
            "git",
            "-c",
            f"safe.directory={_AMEM_ROOT.as_posix()}",
            "-C",
            str(_AMEM_ROOT),
            "rev-parse",
            "HEAD",
        ],
        text=True,
    ).strip()
    if actual != AMEM_COMMIT:
        raise RuntimeError(f"A-Mem commit mismatch: expected {AMEM_COMMIT}, found {actual}")


def _manifest(run_dir: Path, dataset_path: Path, args: argparse.Namespace) -> dict:
    payload = common.manifest_base(run_dir, dataset_path, args)
    payload["system"] = "A-Mem"
    payload["runner_sha256"] = common.sha256(Path(__file__))
    payload["amem"] = {
        "source": "WujiangXu/AgenticMemory",
        "source_path": str(_AMEM_SOURCE),
        "commit": AMEM_COMMIT,
        "source_sha256": common.sha256(_AMEM_SOURCE),
        "index_identity": INDEX_IDENTITY,
        "algorithm": "paper note construction + memory evolution + link expansion + query keywords",
        "evolution_neighbors": EVOLUTION_NEIGHBORS,
        "evolution_threshold": EVOLUTION_THRESHOLD,
        "category_k": {str(key): value for key, value in CATEGORY_K.items()},
        "embedding_override_for_gaama_parity": common.EMBEDDING_MODEL,
        "temperature_override_for_gaama_parity": 0,
        "document_unit": "one nonempty dated speaker turn",
        "captions_in_content": False,
        "speaker_names_in_content": True,
    }
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(_LOCOMO_DIR / "locomo10.json"))
    parser.add_argument("--run-dir", default=str(_HERE / "data" / "results" / "amem_gpt4omini_gaama_parity_2026-10-04"))
    parser.add_argument("--samples", nargs="*", default=None)
    parser.add_argument("--max-sessions", type=int, default=0)
    parser.add_argument("--max-questions", type=int, default=0)
    parser.add_argument("--build-workers", type=int, default=5)
    parser.add_argument("--eval-workers", type=int, default=20)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()

    common.ensure_openai_key()
    common.assert_gaama_protocol()
    _assert_amem_commit()
    dataset_path = Path(args.dataset).resolve()
    run_dir = Path(args.run_dir).resolve()
    if args.fresh and run_dir.exists():
        _safe_remove(run_dir, run_dir.parent)
    store_root = run_dir / "stores"
    results_dir = run_dir / "results"
    usage_dir = run_dir / "usage"
    for path in (store_root, results_dir, usage_dir):
        path.mkdir(parents=True, exist_ok=True)
    common.enable_full_log(run_dir / "full.log")
    _configure_upstream_log(run_dir / "amem_upstream_full.log")
    common.USAGE.patch()
    amem_module = _load_amem_module()

    manifest = _manifest(run_dir, dataset_path, args)
    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists() and not args.fresh:
        prior = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key in ("dataset_sha256", "models", "evaluation", "amem", "runner_sha256"):
            if prior.get(key) != manifest.get(key):
                raise RuntimeError(f"Manifest mismatch for {key}; use a new run directory")
    else:
        common.json_write(manifest_path, manifest)

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    selected = [sample for sample in dataset if not args.samples or sample.get("sample_id") in args.samples]
    expected_ids = set(args.samples or [])
    if expected_ids and {sample["sample_id"] for sample in selected} != expected_ids:
        raise ValueError("One or more requested sample IDs are absent from the dataset")

    with ThreadPoolExecutor(max_workers=min(args.build_workers, len(selected) or 1)) as pool:
        futures = {
            pool.submit(
                _build_one,
                amem_module,
                sample,
                store_root,
                run_dir,
                args.fresh,
                args.max_sessions,
            ): sample["sample_id"]
            for sample in selected
        }
        for future in as_completed(futures):
            future.result()

    all_results = []
    for sample in selected:
        all_results.extend(
            _evaluate_sample(
                amem_module,
                sample,
                store_root,
                results_dir,
                args.max_questions,
                args.eval_workers,
                args.fresh,
            )
        )

    if not args.samples and not args.max_sessions and not args.max_questions:
        row, validation = common.finalize_results(all_results, results_dir, "A-Mem GAAMA parity")
    else:
        validation = common.validate_results(all_results)
        row = common.agg.print_report(all_results, "A-Mem GAAMA parity smoke")
        common.json_write(results_dir / "validation.json", validation)
        common.json_write(results_dir / "_summary_smoke.json", row)
    usage = common.save_usage(usage_dir / "combined.json")
    print(f"Results: {results_dir}", flush=True)
    print(f"Usage: {usage_dir / 'combined.json'} (${usage['estimated_total_cost_usd']:.4f})", flush=True)
    print(f"Validation: {validation}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
