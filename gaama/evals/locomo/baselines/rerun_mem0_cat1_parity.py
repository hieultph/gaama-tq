"""Rerun LoCoMo category 1 against frozen Mem0 GAAMA-parity stores."""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import locomo_parity_common as common
import run_mem0_locomo_parity as mem0_runner


CAT1 = 1
EXPECTED_CAT1 = common.EXPECTED_CATEGORY_COUNTS[CAT1]


def _cat1_questions(sample: dict) -> list[tuple[int, dict]]:
    return [
        (question_idx, qa)
        for question_idx, qa in common.questions(sample)
        if int(qa["category"]) == CAT1
    ]


def _validate_source(source_run: Path, dataset_path: Path) -> dict:
    manifest_path = source_run / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing source manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {
        "dataset_sha256": common.sha256(dataset_path),
        "models": {"llm": common.LLM_MODEL, "embedding": common.EMBEDDING_MODEL},
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise RuntimeError(f"Source run mismatch for {key}")
    mem0 = manifest.get("mem0", {})
    if mem0.get("index_identity") != mem0_runner.INDEX_IDENTITY or mem0.get("top_k") != 50:
        raise RuntimeError("Source run is not the validated Mem0 top-50 index")
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    for sample_id in (sample["sample_id"] for sample in dataset):
        marker = source_run / "stores" / sample_id / "index_complete.json"
        if not marker.exists():
            raise FileNotFoundError(f"Missing completed source store: {marker}")
        saved = json.loads(marker.read_text(encoding="utf-8"))
        if saved.get("index_identity") != mem0_runner.INDEX_IDENTITY:
            raise RuntimeError(f"Mismatched source store identity for {sample_id}")
    return manifest


def _evaluate_sample(sample: dict, store_root: Path, results_dir: Path, workers: int) -> list[dict]:
    from mem0 import Memory

    sample_id = sample["sample_id"]
    qa_rows = _cat1_questions(sample)
    memory = Memory.from_config(mem0_runner._mem0_config(store_root / sample_id))
    retrieval_started = time.time()
    retrieved = mem0_runner._retrieve(memory, sample_id, qa_rows)
    retrieval_seconds = time.time() - retrieval_started
    rows = []
    evaluation_started = time.time()
    with ThreadPoolExecutor(max_workers=min(workers, len(retrieved) or 1)) as pool:
        futures = {
            pool.submit(mem0_runner._evaluate_one, sample_id, item): item[0]
            for item in retrieved
        }
        for future in as_completed(futures):
            rows.append(future.result())
    rows.sort(key=lambda row: int(row["question_idx"]))
    common.validate_results(rows, len(qa_rows))
    common.write_conversation_results(rows, results_dir, sample_id)
    reward = sum(float(row["reward"]) for row in rows) / max(1, len(rows))
    print(
        f"[{sample_id}] Cat-1 n={len(rows)} reward={reward:.4f} "
        f"retrieval={retrieval_seconds:.1f}s "
        f"eval={time.time() - evaluation_started:.1f}s",
        flush=True,
    )
    return rows


def _compare(original_results: Path, rerun_rows: list[dict]) -> dict:
    original = {}
    for path in sorted(original_results.glob("conv-*.jsonl")):
        for row in common.jsonl_read(path):
            if int(row.get("category", 0)) == CAT1:
                original[(row["sample_id"], int(row["question_idx"]))] = row
    rerun = {(row["sample_id"], int(row["question_idx"])): row for row in rerun_rows}
    if set(original) != set(rerun):
        raise ValueError("Original and rerun Cat-1 keys differ")
    deltas = [float(rerun[key]["reward"]) - float(original[key]["reward"]) for key in original]
    changed = [delta for delta in deltas if abs(delta) > 1e-12]
    original_mean = sum(float(row["reward"]) for row in original.values()) / len(original)
    rerun_mean = sum(float(row["reward"]) for row in rerun.values()) / len(rerun)
    return {
        "rows": len(rerun),
        "original_mean_reward": round(original_mean, 9),
        "rerun_mean_reward": round(rerun_mean, 9),
        "original_percent": round(100 * original_mean, 6),
        "rerun_percent": round(100 * rerun_mean, 6),
        "delta_percentage_points": round(100 * (rerun_mean - original_mean), 6),
        "changed_rewards": len(changed),
        "mean_absolute_reward_delta": round(sum(abs(delta) for delta in deltas) / len(deltas), 9),
        "max_absolute_reward_delta": round(max(abs(delta) for delta in deltas), 9),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(common._LOCOMO_DIR / "locomo10.json"))
    parser.add_argument(
        "--source-run",
        default=str(
            Path(__file__).resolve().parent
            / "data"
            / "results"
            / "mem0_gpt4omini_top50_parity_2026-10-04"
        ),
    )
    parser.add_argument(
        "--run-dir",
        default=str(
            Path(__file__).resolve().parent
            / "data"
            / "results"
            / "mem0_cat1_top50_parity_rerun_2026-10-04"
        ),
    )
    parser.add_argument("--eval-workers", type=int, default=20)
    args = parser.parse_args()

    common.ensure_openai_key()
    common.assert_gaama_protocol()
    dataset_path = Path(args.dataset).resolve()
    source_run = Path(args.source_run).resolve()
    run_dir = Path(args.run_dir).resolve()
    results_dir = run_dir / "results"
    usage_dir = run_dir / "usage"
    results_dir.mkdir(parents=True, exist_ok=True)
    usage_dir.mkdir(parents=True, exist_ok=True)
    common.enable_full_log(run_dir / "full.log")
    common.USAGE.patch()

    source_manifest = _validate_source(source_run, dataset_path)
    manifest = common.manifest_base(run_dir, dataset_path, args)
    manifest.update(
        {
            "system": "Mem0 Cat-1 top-50 GAAMA parity rerun",
            "runner_sha256": common.sha256(Path(__file__)),
            "source_run": str(source_run),
            "source_manifest_sha256": common.sha256(source_run / "manifest.json"),
            "source_runner_sha256": source_manifest["runner_sha256"],
            "source_store_identity": mem0_runner.INDEX_IDENTITY,
            "category": CAT1,
            "expected_rows": EXPECTED_CAT1,
            "stores_read_only": True,
        }
    )
    common.json_write(run_dir / "manifest.json", manifest)

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    all_results = []
    for sample in dataset:
        all_results.extend(
            _evaluate_sample(sample, source_run / "stores", results_dir, args.eval_workers)
        )
    validation = common.validate_results(all_results, EXPECTED_CAT1)
    if validation["category_counts"] != {1: EXPECTED_CAT1, 2: 0, 3: 0, 4: 0}:
        raise ValueError(f"Unexpected category counts: {validation['category_counts']}")
    rerun_mean = sum(float(row["reward"]) for row in all_results) / len(all_results)
    summary = {
        "system": "Mem0 Cat-1 top-50 GAAMA parity rerun",
        "category": 1,
        "N": len(all_results),
        "mean_reward": round(rerun_mean, 9),
        "percent": round(100 * rerun_mean, 6),
    }
    comparison = _compare(source_run / "results", all_results)
    common.json_write(results_dir / "summary.json", summary)
    common.json_write(results_dir / "validation.json", validation)
    common.json_write(results_dir / "comparison_to_original.json", comparison)
    usage = common.save_usage(usage_dir / "combined.json")
    print(f"Cat-1 rerun: {summary}", flush=True)
    print(f"Comparison: {comparison}", flush=True)
    print(f"Usage: ${usage['estimated_total_cost_usd']:.6f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
