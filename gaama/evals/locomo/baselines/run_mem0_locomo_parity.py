"""Fresh Mem0 LoCoMo run under GAAMA's exact answer/judge/budget protocol."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_LOCOMO_DIR = _HERE.parent
_REPO_ROOT = _LOCOMO_DIR.parents[2]
sys.path.insert(0, str(_HERE))

import locomo_parity_common as common  # noqa: E402

MEM0_VERSION = "2.0.15"
TOP_K = 50
INDEX_IDENTITY = (
    f"locomo-turn-v2|mem0={MEM0_VERSION}|llm={common.LLM_MODEL}|"
    f"embedding={common.EMBEDDING_MODEL}|dated-speaker-content|top_k={TOP_K}|captions=excluded"
)


def _mem0_config(store: Path) -> dict:
    return {
        "llm": {
            "provider": "openai",
            "config": {"model": common.LLM_MODEL, "temperature": 0},
        },
        "embedder": {
            "provider": "openai",
            "config": {"model": common.EMBEDDING_MODEL},
        },
        "vector_store": {
            "provider": "chroma",
            "config": {"collection_name": "mem0_locomo", "path": str(store)},
        },
    }


def _safe_remove(path: Path, run_dir: Path) -> None:
    resolved = path.resolve()
    if not resolved.is_relative_to(run_dir.resolve()):
        raise ValueError(f"Refusing to remove path outside run directory: {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)


def _build_one(sample: dict, store_root: Path, run_dir: Path, force: bool) -> dict:
    from mem0 import Memory

    sample_id = sample["sample_id"]
    store = store_root / sample_id
    marker = store / "index_complete.json"
    if marker.exists() and not force:
        saved = json.loads(marker.read_text(encoding="utf-8"))
        if saved.get("index_identity") != INDEX_IDENTITY:
            raise RuntimeError(f"Mismatched Mem0 store identity for {sample_id}")
        print(f"[{sample_id}] reusing completed Mem0 store", flush=True)
        return saved
    _safe_remove(store, run_dir)
    store.mkdir(parents=True, exist_ok=True)
    memory = Memory.from_config(_mem0_config(store))
    conversation = sample["conversation"]
    first_speaker = conversation.get("speaker_a")
    turns_added = 0
    sessions_added = 0
    started = time.time()
    with common.USAGE.scope(
        sample_id,
        chat_phase="construction_llm",
        embedding_phase="index_embeddings",
    ):
        for _session_index, turns, date in common.sorted_sessions(sample):
            messages = []
            for turn in turns:
                if not turn.get("text"):
                    continue
                role = "user" if turn.get("speaker") == first_speaker else "assistant"
                messages.append({"role": role, "content": common.turn_content(turn, date)})
            if not messages:
                continue
            memory.add(messages, user_id=sample_id)
            turns_added += len(messages)
            sessions_added += 1
    payload = {
        "sample_id": sample_id,
        "index_identity": INDEX_IDENTITY,
        "turns": turns_added,
        "sessions": sessions_added,
        "seconds": round(time.time() - started, 3),
    }
    common.json_write(marker, payload)
    print(f"[{sample_id}] Mem0 build complete: {turns_added} turns in {payload['seconds']:.1f}s", flush=True)
    return payload


def _retrieve(memory, sample_id: str, qa_rows: list[tuple[int, dict]]) -> list[tuple[int, dict, list[str]]]:
    retrieved = []
    with common.USAGE.scope(
        sample_id,
        chat_phase="retrieval_llm",
        embedding_phase="retrieval_embeddings",
    ):
        for question_idx, qa in qa_rows:
            response = memory.search(
                qa["question"],
                filters={"user_id": sample_id},
                top_k=TOP_K,
            )
            items = response.get("results") if isinstance(response, dict) else response
            texts = [
                (item.get("memory") or item.get("text") or "").strip()
                for item in (items or [])
            ]
            retrieved.append((question_idx, qa, [text for text in texts if text]))
    return retrieved


def _evaluate_one(sample_id: str, item: tuple[int, dict, list[str]]) -> dict:
    question_idx, qa, ranked = item
    with common.USAGE.scope(
        sample_id,
        chat_phase="answer_judge_llm",
        embedding_phase="unused_answer_embeddings",
    ):
        row = common.evaluate_ranked(sample_id, question_idx, qa, ranked)
    pack, _payload_words = common.trimmed_pack(ranked)
    row["mem0_top_k"] = TOP_K
    row["retrieved_items_raw"] = len(ranked)
    row["retrieved_items_after_trim"] = len(pack.episodes)
    row["retrieved_words_raw"] = sum(len(text.split()) for text in ranked)
    row["retrieved_candidates"] = ranked
    return row


def _evaluate_sample(
    sample: dict,
    store_root: Path,
    results_dir: Path,
    max_questions: int,
    eval_workers: int,
    force: bool,
) -> list[dict]:
    from mem0 import Memory

    sample_id = sample["sample_id"]
    qa_rows = common.questions(sample, max_questions)
    output_path = results_dir / f"{sample_id}.jsonl"
    if output_path.exists() and not force:
        existing = common.reusable_audit_rows(results_dir, sample_id, len(qa_rows))
        if existing:
            print(f"[{sample_id}] reusing {len(existing)} evaluated rows", flush=True)
            return existing
    memory = Memory.from_config(_mem0_config(store_root / sample_id))
    retrieval_started = time.time()
    retrieved = _retrieve(memory, sample_id, qa_rows)
    retrieval_seconds = time.time() - retrieval_started
    rows = []
    evaluation_started = time.time()
    with ThreadPoolExecutor(max_workers=min(eval_workers, len(retrieved) or 1)) as pool:
        futures = {pool.submit(_evaluate_one, sample_id, item): item[0] for item in retrieved}
        for future in as_completed(futures):
            rows.append(future.result())
    rows.sort(key=lambda row: int(row["question_idx"]))
    validation = common.validate_results(rows, len(qa_rows))
    common.write_conversation_results(rows, results_dir, sample_id)
    reward = sum(float(row["reward"]) for row in rows) / max(1, len(rows))
    print(
        f"[{sample_id}] Mem0 n={len(rows)} reward={reward:.4f} "
        f"retrieval={retrieval_seconds:.1f}s eval={time.time() - evaluation_started:.1f}s "
        f"payload_mean={validation['payload_words']['mean']:.1f}",
        flush=True,
    )
    return rows


def _manifest(run_dir: Path, dataset_path: Path, args: argparse.Namespace) -> dict:
    payload = common.manifest_base(run_dir, dataset_path, args)
    payload["system"] = "Mem0"
    payload["runner_sha256"] = common.sha256(Path(__file__))
    payload["mem0"] = {
        "package": "mem0ai",
        "version": MEM0_VERSION,
        "index_identity": INDEX_IDENTITY,
        "top_k": TOP_K,
        "vector_store": "chroma",
        "separate_store_per_conversation": True,
        "fresh_store": True,
        "document_unit": "one nonempty dated speaker turn, ingested session by session",
        "captions_in_content": False,
        "speaker_names_in_content": True,
    }
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(_LOCOMO_DIR / "locomo10.json"))
    parser.add_argument("--run-dir", default=str(_HERE / "data" / "results" / "mem0_gpt4omini_top50_parity_2026-10-04"))
    parser.add_argument("--samples", nargs="*", default=None)
    parser.add_argument("--max-questions", type=int, default=0)
    parser.add_argument("--build-workers", type=int, default=5)
    parser.add_argument("--eval-workers", type=int, default=20)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()

    common.ensure_openai_key()
    common.assert_gaama_protocol()
    if importlib.metadata.version("mem0ai") != MEM0_VERSION:
        raise RuntimeError(
            f"Mem0 version mismatch: expected {MEM0_VERSION}, found {importlib.metadata.version('mem0ai')}"
        )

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
    common.USAGE.patch()

    manifest = _manifest(run_dir, dataset_path, args)
    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists() and not args.fresh:
        prior = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key in ("dataset_sha256", "models", "evaluation", "mem0", "runner_sha256"):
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
            pool.submit(_build_one, sample, store_root, run_dir, args.fresh): sample["sample_id"]
            for sample in selected
        }
        for future in as_completed(futures):
            future.result()

    all_results = []
    for sample in selected:
        all_results.extend(
            _evaluate_sample(
                sample,
                store_root,
                results_dir,
                args.max_questions,
                args.eval_workers,
                args.fresh,
            )
        )

    if not args.samples and not args.max_questions:
        row, validation = common.finalize_results(all_results, results_dir, "Mem0 top-50 GAAMA parity")
    else:
        validation = common.validate_results(all_results)
        row = common.agg.print_report(all_results, "Mem0 top-50 GAAMA parity smoke")
        common.json_write(results_dir / "validation.json", validation)
        common.json_write(results_dir / "_summary_smoke.json", row)
    usage = common.save_usage(usage_dir / "combined.json")
    print(f"Results: {results_dir}", flush=True)
    print(f"Usage: {usage_dir / 'combined.json'} (${usage['estimated_total_cost_usd']:.4f})", flush=True)
    print(f"Validation: {validation}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
