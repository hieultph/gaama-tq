"""Run HippoRAG 2 on LoCoMo-10 under GAAMA's exact evaluation protocol.

HippoRAG 2 supplies only ranked retrieval results. Answer generation, the
1,000-word context trim, fractional judging, and result aggregation are reused
verbatim from GAAMA through ``common.gaama_bridge``.

The controlled configuration is:
  - GPT-4o-mini, temperature 0, for OpenIE and recognition memory
  - text-embedding-3-small for passages, entities, facts, and queries
  - one isolated index per LoCoMo conversation
  - one dated speaker turn per HippoRAG passage
  - native HippoRAG 2 dense + recognition-memory + PPR retrieval
"""
from __future__ import annotations

import argparse
import atexit
import hashlib
import inspect
import json
import os
import subprocess
import sys
import threading
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

_HERE = Path(__file__).resolve().parent
_LOCOMO_DIR = _HERE.parent
_REPO_ROOT = _LOCOMO_DIR.parents[2]
sys.path.insert(0, str(_HERE))

from common import aggregate as agg  # noqa: E402
from common import gaama_bridge as gb  # noqa: E402

CATEGORIES = {1, 2, 3, 4}
EXPECTED_CATEGORY_COUNTS = {1: 282, 2: 321, 3: 96, 4: 841}
EXPECTED_TOTAL = sum(EXPECTED_CATEGORY_COUNTS.values())
HIPPO_COMMIT = "2bfd831417202b49cda9da7973e141a456e16872"
LLM_MODEL = "gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-3-small"
INDEX_IDENTITY = (
    f"locomo-turn-v1|hipporag={HIPPO_COMMIT}|llm={LLM_MODEL}|"
    f"embedding={EMBEDDING_MODEL}|captions=excluded"
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _jsonl_read(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _usage_delta(after: dict, before: dict) -> dict:
    result = {}
    for key in ("calls", "prompt_tokens", "cached_prompt_tokens", "completion_tokens", "reasoning_tokens"):
        result[key] = int(after.get(key, 0)) - int(before.get(key, 0))
    result["models"] = {
        model: int(count) - int(before.get("models", {}).get(model, 0))
        for model, count in after.get("models", {}).items()
        if int(count) - int(before.get("models", {}).get(model, 0))
    }
    return result


def _usage_add(total: dict, row: dict) -> None:
    for key in ("calls", "prompt_tokens", "cached_prompt_tokens", "completion_tokens", "reasoning_tokens"):
        total[key] = int(total.get(key, 0)) + int(row.get(key, 0))
    models = total.setdefault("models", {})
    for model, count in row.get("models", {}).items():
        models[model] = models.get(model, 0) + int(count)


def _usage_cost(usage: dict, *, embedding: bool = False) -> float:
    prompt = int(usage.get("prompt_tokens", 0))
    cached = min(prompt, int(usage.get("cached_prompt_tokens", 0)))
    completion = int(usage.get("completion_tokens", 0))
    if embedding:
        return prompt / 1_000_000 * 0.02
    uncached = prompt - cached
    return uncached / 1_000_000 * 0.15 + cached / 1_000_000 * 0.075 + completion / 1_000_000 * 0.60


class _TeeStream:
    def __init__(self, terminal, log_handle):
        self.terminal = terminal
        self.log_handle = log_handle
        self.lock = threading.Lock()

    def write(self, text):
        with self.lock:
            self.terminal.write(text)
            self.log_handle.write(text)
        return len(text)

    def flush(self):
        with self.lock:
            self.terminal.flush()
            self.log_handle.flush()

    def isatty(self):
        return False


def _enable_full_log(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a", encoding="utf-8", buffering=1)
    stdout_tee = _TeeStream(sys.__stdout__, handle)
    stderr_tee = _TeeStream(sys.__stderr__, handle)
    sys.stdout = stdout_tee
    sys.stderr = stderr_tee

    def _close_log() -> None:
        stdout_tee.flush()
        stderr_tee.flush()
        sys.stdout = sys.__stdout__
        sys.stderr = sys.__stderr__
        handle.close()

    atexit.register(_close_log)


def _assert_gaama_protocol() -> None:
    import config as locomo_config
    from gaama.services.answer_from_memory import answer_from_memory

    expected = {
        "word_budget": 1000,
        "llm_model": LLM_MODEL,
        "eval_model": LLM_MODEL,
        "embedding_model": EMBEDDING_MODEL,
        "answer_max_tokens": 512,
    }
    actual = {
        "word_budget": locomo_config.MAX_MEMORY_WORDS,
        "llm_model": locomo_config.LLM_MODEL,
        "eval_model": locomo_config.EVAL_MODEL,
        "embedding_model": locomo_config.EMBEDDING_MODEL,
        "answer_max_tokens": inspect.signature(answer_from_memory).parameters["max_tokens"].default,
    }
    if actual != expected:
        raise RuntimeError(f"GAAMA protocol drift detected: expected {expected}, found {actual}.")
    if gb.MAX_MEMORY_WORDS != expected["word_budget"] or gb.EVAL_MODEL != expected["eval_model"]:
        raise RuntimeError("GAAMA bridge constants no longer match the LoCoMo configuration.")


def _turn_documents(sample: dict) -> list[str]:
    """Match GAAMA's ``_session_to_events`` content serialization exactly."""
    conversation = sample["conversation"]
    docs = []
    session_keys = sorted(
        (
            key for key, value in conversation.items()
            if key.startswith("session_")
            and not key.endswith("_date_time")
            and isinstance(value, list)
        ),
        key=lambda key: int(key.split("_")[1]),
    )
    for key in session_keys:
        date = conversation.get(f"{key}_date_time")
        for turn in conversation[key]:
            text = str(turn.get("text", "") or "")
            if not text.strip():
                continue
            speaker = turn.get("speaker", "user")
            content = f"[{date}] {speaker}: {text}" if date else f"{speaker}: {text}"
            docs.append(content)
    return docs


def _questions(sample: dict, max_questions: int = 0) -> list[tuple[int, dict]]:
    rows = [
        (idx, qa)
        for idx, qa in enumerate(sample.get("qa", []))
        if qa.get("category") in CATEGORIES and qa.get("answer")
    ]
    return rows[:max_questions] if max_questions else rows


def _tracking_classes():
    from hipporag.embedding_model.OpenAI import OpenAIEmbeddingModel
    from hipporag.llm.openai_gpt import CacheOpenAI

    class TrackingCacheOpenAI(CacheOpenAI):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.phase = "unassigned"
            self.usage: dict[str, dict] = {}

        def infer(self, *args, **kwargs):
            message, metadata, cache_hit = super().infer(*args, **kwargs)
            bucket = self.usage.setdefault(self.phase, {})
            bucket["calls"] = bucket.get("calls", 0) + 1
            if cache_hit:
                bucket["cache_hits"] = bucket.get("cache_hits", 0) + 1
            else:
                bucket["prompt_tokens"] = bucket.get("prompt_tokens", 0) + int(metadata.get("prompt_tokens", 0))
                bucket["cached_prompt_tokens"] = bucket.get("cached_prompt_tokens", 0) + int(metadata.get("cached_tokens", 0))
                bucket["completion_tokens"] = bucket.get("completion_tokens", 0) + int(metadata.get("completion_tokens", 0))
                bucket["reasoning_tokens"] = bucket.get("reasoning_tokens", 0) + int(metadata.get("reasoning_tokens", 0))
            model = metadata.get("model")
            if model:
                models = bucket.setdefault("models", {})
                models[model] = models.get(model, 0) + 1
            return message, metadata, cache_hit

    class TrackingOpenAIEmbeddingModel(OpenAIEmbeddingModel):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.phase = "unassigned"
            self.usage: dict[str, dict] = {}

        def encode(self, texts):
            result = super().encode(texts)
            bucket = self.usage.setdefault(self.phase, {})
            bucket["calls"] = bucket.get("calls", 0) + 1
            bucket["prompt_tokens"] = bucket.get("prompt_tokens", 0) + int((self.last_usage or {}).get("prompt_tokens", 0))
            bucket["total_tokens"] = bucket.get("total_tokens", 0) + int((self.last_usage or {}).get("total_tokens", 0))
            return result

    return TrackingCacheOpenAI, TrackingOpenAIEmbeddingModel


def _new_hipporag(index_dir: Path):
    from hipporag import HippoRAG
    from hipporag.utils.config_utils import BaseConfig

    TrackingCacheOpenAI, TrackingOpenAIEmbeddingModel = _tracking_classes()
    config = BaseConfig(
        save_dir=str(index_dir),
        llm_name=LLM_MODEL,
        embedding_model_name=EMBEDDING_MODEL,
        embedding_provider="openai",
        temperature=0,
        seed=None,
        preprocess_chunk_max_token_size=None,
        synonymy_edge_sim_threshold=0.8,
        linking_top_k=5,
        retrieval_top_k=80,
        damping=0.5,
        passage_node_weight=0.05,
        openie_max_workers=8,
        openie_ner_max_tokens=2048,
        openie_triple_max_tokens=4096,
        llm_api_key_env="OPENAI_API_KEY",
        embedding_api_key_env="OPENAI_API_KEY",
    )
    llm = TrackingCacheOpenAI(
        cache_dir=str(index_dir / "llm_cache"),
        global_config=config,
        max_retries=config.max_retry_attempts,
    )
    embedding = TrackingOpenAIEmbeddingModel(global_config=config, embedding_model_name=EMBEDDING_MODEL)
    hippo = HippoRAG(
        global_config=config,
        extraction_llm=llm,
        qa_llm=llm,
        embedding_model=embedding,
        index_identity=INDEX_IDENTITY,
    )
    return hippo, llm, embedding, config


def _validate_results(rows: list[dict], expected: int | None = None) -> dict:
    keys = [(row["sample_id"], int(row["question_idx"])) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate (sample_id, question_idx) result keys detected.")
    if expected is not None and len(rows) != expected:
        raise ValueError(f"Expected {expected} results, found {len(rows)}.")
    payload_counts = [
        int(row.get("retrieved_words", len(row.get("retrieved_memory", "").split())))
        for row in rows
    ]
    too_long = [key for key, count in zip(keys, payload_counts) if count > 1000]
    if too_long:
        raise ValueError(f"Retrieved context exceeded 1,000 words for {too_long[:5]}.")
    counts = {category: 0 for category in sorted(CATEGORIES)}
    for row in rows:
        counts[int(row["category"])] += 1
    return {
        "rows": len(rows),
        "category_counts": counts,
        "max_retrieved_words": max(payload_counts, default=0),
        "max_rendered_context_words": max((len(row.get("retrieved_memory", "").split()) for row in rows), default=0),
    }


def _manifest(run_dir: Path, hippo_repo: Path, dataset_path: Path, args: argparse.Namespace) -> dict:
    source_files = {
        "hipporag_runner": Path(__file__),
        "answer_prompt": _REPO_ROOT / "gaama" / "prompts" / "answer_from_memory.md",
        "judge_and_harness": _LOCOMO_DIR / "locomo_eval.py",
        "gaama_bridge": _HERE / "common" / "gaama_bridge.py",
        "gaama_config": _LOCOMO_DIR / "config.py",
        "gaama_openai_adapter": _REPO_ROOT / "gaama" / "adapters" / "openai_llm.py",
        "hipporag_ner_prompt": hippo_repo / "src" / "hipporag" / "prompts" / "templates" / "ner.py",
        "hipporag_triple_prompt": hippo_repo / "src" / "hipporag" / "prompts" / "templates" / "triple_extraction.py",
        "hipporag_recognition_prompt": hippo_repo / "src" / "hipporag" / "prompts" / "filter_default_prompt.py",
    }
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir.resolve()),
        "dataset": str(dataset_path.resolve()),
        "dataset_sha256": _sha256(dataset_path),
        "hipporag_repo": str(hippo_repo.resolve()),
        "hipporag_commit": HIPPO_COMMIT,
        "index_identity": INDEX_IDENTITY,
        "models": {"llm": LLM_MODEL, "embedding": EMBEDDING_MODEL},
        "evaluation": {
            "categories": sorted(CATEGORIES),
            "expected_category_counts": EXPECTED_CATEGORY_COUNTS,
            "expected_total": EXPECTED_TOTAL,
            "word_budget": gb.MAX_MEMORY_WORDS,
            "answer_temperature": 0,
            "answer_max_tokens": 512,
            "judge_temperature": 0,
            "judge_max_tokens": 400,
        },
        "hipporag": {
            "document_unit": "one nonempty dated speaker turn",
            "captions_in_content": False,
            "separate_index_per_conversation": True,
            "temperature": 0,
            "preprocess_chunk_max_token_size": None,
            "synonymy_edge_sim_threshold": 0.8,
            "linking_top_k": 5,
            "retrieval_top_k": 80,
            "damping": 0.5,
            "passage_node_weight": 0.05,
            "openie_max_workers": 8,
        },
        "arguments": vars(args),
        "source_sha256": {name: _sha256(path) for name, path in source_files.items()},
    }


def _assert_prerequisites(hippo_repo: Path) -> None:
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not available in this process.")
    actual = subprocess.check_output(
        ["git", "-c", f"safe.directory={hippo_repo.as_posix()}", "-C", str(hippo_repo), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if actual != HIPPO_COMMIT:
        raise RuntimeError(f"HippoRAG commit mismatch: expected {HIPPO_COMMIT}, found {actual}.")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-path", default=str(_REPO_ROOT / "third_party" / "HippoRAG"))
    parser.add_argument("--dataset", default=str(_LOCOMO_DIR / "locomo10.json"))
    parser.add_argument("--run-dir", default=str(_HERE / "data" / "results" / "hipporag2_gpt4omini_2026-10-04"))
    parser.add_argument("--samples", nargs="*", default=None)
    parser.add_argument("--max-questions", type=int, default=0)
    parser.add_argument("--eval-workers", type=int, default=20)
    parser.add_argument("--skip-index", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--log-file", default=None)
    args = parser.parse_args()

    hippo_repo = Path(args.repo_path).resolve()
    dataset_path = Path(args.dataset).resolve()
    run_dir = Path(args.run_dir).resolve()
    index_root = run_dir / "indexes"
    results_dir = run_dir / "results"
    usage_dir = run_dir / "usage"
    for path in (index_root, results_dir, usage_dir):
        path.mkdir(parents=True, exist_ok=True)

    _enable_full_log(Path(args.log_file).resolve() if args.log_file else run_dir / "full.log")
    _assert_gaama_protocol()

    _assert_prerequisites(hippo_repo)
    manifest_path = run_dir / "manifest.json"
    manifest = _manifest(run_dir, hippo_repo, dataset_path, args)
    if manifest_path.exists() and not args.force:
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key in ("dataset_sha256", "hipporag_commit", "index_identity", "source_sha256"):
            if previous.get(key) != manifest.get(key):
                raise RuntimeError(f"Run manifest mismatch for {key}; use a new --run-dir.")
    else:
        _json_write(manifest_path, manifest)

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    selected = [
        (idx, sample)
        for idx, sample in enumerate(dataset)
        if not args.samples or sample.get("sample_id", f"conv-{idx}") in args.samples
    ]

    all_results: list[dict] = []
    all_usage = {"openie_llm": {}, "retrieval_llm": {}, "index_embeddings": {}, "retrieval_embeddings": {}, "answer_judge_llm": {}}

    for sample_idx, sample in selected:
        sample_id = sample.get("sample_id", f"conv-{sample_idx}")
        docs = _turn_documents(sample)
        qa_rows = _questions(sample, args.max_questions)
        index_dir = index_root / sample_id
        marker = index_dir / "index_complete.json"
        output_path = results_dir / f"{sample_id}.jsonl"
        usage_path = usage_dir / f"{sample_id}.json"
        print(f"[{sample_id}] passages={len(docs)} questions={len(qa_rows)}", flush=True)

        hippo, hippo_llm, hippo_embedding, _config = _new_hipporag(index_dir)
        try:
            if not args.skip_index and (args.force or not marker.exists()):
                t0 = time.time()
                hippo_llm.phase = "openie_llm"
                hippo_embedding.phase = "index_embeddings"
                hippo.index(docs)
                marker_payload = {
                    "sample_id": sample_id,
                    "passages": len(docs),
                    "index_identity": INDEX_IDENTITY,
                    "seconds": round(time.time() - t0, 3),
                    "llm_usage": hippo_llm.usage.get("openie_llm", {}),
                    "embedding_usage": hippo_embedding.usage.get("index_embeddings", {}),
                }
                _json_write(marker, marker_payload)
                print(f"[{sample_id}] indexing complete in {marker_payload['seconds']:.1f}s", flush=True)
            elif not marker.exists():
                raise RuntimeError(f"Missing completed index for {sample_id}: {marker}")
            else:
                print(f"[{sample_id}] reusing completed index", flush=True)

            if args.skip_eval:
                continue
            if output_path.exists() and not args.force:
                existing = _jsonl_read(output_path)
                if len(existing) == len(qa_rows):
                    _validate_results(existing, len(qa_rows))
                    all_results.extend(existing)
                    print(f"[{sample_id}] reusing {len(existing)} completed evaluations", flush=True)
                    if usage_path.exists():
                        saved_usage = json.loads(usage_path.read_text(encoding="utf-8"))
                        for stage, usage in saved_usage.items():
                            if stage in all_usage:
                                _usage_add(all_usage[stage], usage)
                    continue

            hippo_llm.phase = "retrieval_llm"
            hippo_embedding.phase = "retrieval_embeddings"
            retrieval_start = time.time()
            solutions = hippo.retrieve([qa["question"] for _, qa in qa_rows], num_to_retrieve=80)
            retrieval_seconds = time.time() - retrieval_start

            from concurrent.futures import ThreadPoolExecutor, as_completed

            answer_usage_before = gb._LLM.usage_snapshot()

            def evaluate_one(position: int) -> dict:
                from gaama.core import RetrievalBudget

                original_idx, qa = qa_rows[position]
                solution = solutions[position]
                ranked = list(solution.docs)
                audit_pack = gb._le._trim_memory_pack(
                    gb.build_pack(ranked),
                    gb.MAX_MEMORY_WORDS,
                    budget=RetrievalBudget(),
                )
                payload_words = sum(
                    len(text.split())
                    for category in ("facts", "reflections", "episodes")
                    for text in getattr(audit_pack, category)
                )
                row = gb.eval_question(
                    sample_id,
                    original_idx,
                    int(qa["category"]),
                    f"cat{qa['category']}",
                    qa["question"],
                    str(qa["answer"]),
                    ranked,
                )
                row["hipporag_doc_scores"] = [float(score) for score in solution.doc_scores]
                row["hipporag_num_docs"] = len(ranked)
                row["retrieved_words"] = payload_words
                row["rendered_context_words"] = len(row["retrieved_memory"].split())
                return row

            evaluated = []
            eval_start = time.time()
            with ThreadPoolExecutor(max_workers=min(args.eval_workers, len(qa_rows) or 1)) as pool:
                futures = {pool.submit(evaluate_one, position): position for position in range(len(qa_rows))}
                for future in as_completed(futures):
                    evaluated.append(future.result())
            evaluated.sort(key=lambda row: int(row["question_idx"]))
            evaluation_seconds = time.time() - eval_start
            validation = _validate_results(evaluated, len(qa_rows))
            agg.write_conversation(evaluated, results_dir, sample_id)
            answer_usage_after = gb._LLM.usage_snapshot()

            index_usage = json.loads(marker.read_text(encoding="utf-8"))
            sample_usage = {
                "openie_llm": index_usage.get("llm_usage", {}),
                "retrieval_llm": hippo_llm.usage.get("retrieval_llm", {}),
                "index_embeddings": index_usage.get("embedding_usage", {}),
                "retrieval_embeddings": hippo_embedding.usage.get("retrieval_embeddings", {}),
                "answer_judge_llm": _usage_delta(answer_usage_after, answer_usage_before),
                "timing": {"retrieval_seconds": round(retrieval_seconds, 3), "evaluation_seconds": round(evaluation_seconds, 3)},
                "validation": validation,
            }
            _json_write(usage_path, sample_usage)
            for stage, usage in sample_usage.items():
                if stage in all_usage:
                    _usage_add(all_usage[stage], usage)
            all_results.extend(evaluated)
            reward = sum(row["reward"] for row in evaluated) / max(1, len(evaluated))
            print(f"[{sample_id}] reward={reward:.4f} retrieval={retrieval_seconds:.1f}s eval={evaluation_seconds:.1f}s", flush=True)
        finally:
            hippo.close()
            hippo_llm.close()
            hippo_embedding.close()

    if args.skip_eval:
        return 0

    expected = EXPECTED_TOTAL if not args.samples and not args.max_questions else None
    validation = _validate_results(all_results, expected)
    if expected is not None and validation["category_counts"] != EXPECTED_CATEGORY_COUNTS:
        raise ValueError(f"Category counts differ from protocol: {validation['category_counts']}")
    row = agg.print_report(all_results, "HippoRAG 2")
    agg.save_summary(row, results_dir, "HippoRAG 2")
    for stage, usage in all_usage.items():
        usage["estimated_cost_usd"] = round(_usage_cost(usage, embedding="embeddings" in stage), 6)
    estimated_total = round(sum(stage["estimated_cost_usd"] for stage in all_usage.values()), 6)
    _json_write(usage_dir / "combined.json", {
        "stages": all_usage,
        "estimated_total_cost_usd": estimated_total,
        "pricing_usd_per_million_tokens": {
            "gpt_4o_mini_input": 0.15,
            "gpt_4o_mini_cached_input": 0.075,
            "gpt_4o_mini_output": 0.60,
            "text_embedding_3_small": 0.02,
        },
        "validation": validation,
    })
    _json_write(results_dir / "validation.json", validation)
    print(f"Results: {results_dir}", flush=True)
    print(f"Usage:   {usage_dir / 'combined.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
