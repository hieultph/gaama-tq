"""Run LoCoMo Categories 2-4 with Mem0's published answer prompt.

The validated full Mem0 run predates full-fidelity candidate audit files, but it
stores each final rank-preserving 1,000-word context. This runner parses those
rendered contexts, requires a byte-exact render round trip, and changes only the
answer prompt and its required two-speaker presentation. The GAAMA fractional
judge remains unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import locomo_parity_common as common
import rerun_mem0_cat1_original_prompt as prompt_runner
from common import gaama_bridge as gb

import locomo_eval


CATEGORIES = {2, 3, 4}
EXPECTED_COUNTS = {1: 0, 2: 321, 3: 96, 4: 841}
EXPECTED_TOTAL = sum(EXPECTED_COUNTS.values())
SYSTEM_NAME = "Mem0 Cat-2/3/4 original-answer-prompt ablation"


def _parse_frozen_context(rendered: str) -> list[str]:
    text = rendered.strip()
    lines = text.splitlines()
    if not lines or lines[0] != "## Episodes (in temporal order)":
        raise ValueError("Frozen context does not have the expected episodes header")
    if any(line and not line.startswith("- ") for line in lines[1:]):
        raise ValueError("Frozen context contains an unparseable memory line")
    items = [line[2:] for line in lines[1:] if line]
    if not items:
        raise ValueError("Frozen context contains no memories")
    round_trip = gb.build_pack(items).to_text(include_citations=False).strip()
    if round_trip != text:
        raise ValueError("Frozen context failed byte-exact render round trip")
    return items


def _source_rows(source_results: Path, sample: dict) -> list[dict]:
    sample_id = sample["sample_id"]
    rows = [
        row
        for row in common.jsonl_read(source_results / f"{sample_id}.jsonl")
        if int(row.get("category", 0)) in CATEGORIES
    ]
    qa_by_index = {idx: qa for idx, qa in common.questions(sample)}
    keys = []
    for row in rows:
        idx = int(row["question_idx"])
        keys.append((sample_id, idx))
        qa = qa_by_index[idx]
        if (
            int(row["category"]) != int(qa["category"])
            or row["question"] != qa["question"]
            or str(row["answer"]) != str(qa["answer"])
        ):
            raise RuntimeError(f"Dataset/source mismatch for {sample_id}:{idx}")
        items = _parse_frozen_context(str(row["retrieved_memory"]))
        payload_words = sum(len(item.split()) for item in items)
        if payload_words > common.WORD_BUDGET:
            raise RuntimeError(f"Source context exceeds budget for {sample_id}:{idx}")
        reward = float(row["reward"])
        if not 0.0 <= reward <= 1.0:
            raise RuntimeError(f"Invalid source reward for {sample_id}:{idx}: {reward}")
    if len(keys) != len(set(keys)):
        raise RuntimeError(f"Duplicate source rows for {sample_id}")
    return sorted(rows, key=lambda row: int(row["question_idx"]))


def _evaluate_one(sample: dict, source: dict, retries: int = 3) -> dict:
    sample_id = sample["sample_id"]
    frozen_context = str(source["retrieved_memory"]).strip()
    items = _parse_frozen_context(frozen_context)
    prompt_template, context = prompt_runner._build_prompt(sample, items)
    if context["retrieved_memory"] != frozen_context:
        raise RuntimeError(f"Frozen context drift for {sample_id}:{source['question_idx']}")
    prompt = prompt_template.replace("{{question}}", str(source["question"]))
    last_problem = ""
    with common.USAGE.scope(sample_id, chat_phase="answer_judge_llm"):
        for attempt in range(1, retries + 1):
            try:
                hypothesis = gb._LLM.complete(
                    prompt,
                    max_tokens=512,
                    model=common.LLM_MODEL,
                    temperature=0,
                ).strip()
                if not hypothesis:
                    last_problem = "empty answer generation"
                    continue
                judged = locomo_eval._compute_hypothesis_reward(
                    str(source["question"]),
                    str(source["answer"]),
                    hypothesis,
                    gb._LLM,
                    llm_model=common.LLM_MODEL,
                    temperature=0,
                )
                justification = str(judged.get("justification", ""))
                if justification.startswith(("LLM judge failed", "JSON parse failed")):
                    last_problem = justification
                    continue
                return {
                    "sample_id": sample_id,
                    "question_idx": int(source["question_idx"]),
                    "category": int(source["category"]),
                    "question_type": f"cat{source['category']}",
                    "question": source["question"],
                    "answer": source["answer"],
                    "hypothesis": hypothesis,
                    "reward": judged["reward"],
                    "justification": justification,
                    "retrieved_memory": frozen_context,
                    "retrieved_words": context["payload_words"],
                    "rendered_context_words": len(frozen_context.split()),
                    "retrieved_items_after_trim": context["retrieved_items_after_trim"],
                    "frozen_context_items": items,
                    "frozen_context_sha256": hashlib.sha256(
                        frozen_context.encode("utf-8")
                    ).hexdigest(),
                    "evaluation_attempts": attempt,
                    "answer_prompt": prompt,
                    "answer_words": len(hypothesis.split()),
                    "speaker_1_items": context["speaker_1_items"],
                    "speaker_2_items": context["speaker_2_items"],
                    "source_reward": source["reward"],
                    "source_hypothesis": source["hypothesis"],
                }
            except Exception as exc:  # noqa: BLE001
                last_problem = f"{type(exc).__name__}: {exc}"
                if attempt == retries:
                    raise
    raise RuntimeError(
        f"Unresolved answer/judge failure for {sample_id}:{source['question_idx']}: {last_problem}"
    )


def _evaluate_sample(
    sample: dict,
    source_results: Path,
    results_dir: Path,
    workers: int,
) -> list[dict]:
    sample_id = sample["sample_id"]
    source_rows = _source_rows(source_results, sample)
    existing = common.reusable_audit_rows(results_dir, sample_id, len(source_rows))
    if existing:
        print(f"[{sample_id}] reusing {len(existing)} completed rows", flush=True)
        return existing
    started = time.time()
    rows = []
    with ThreadPoolExecutor(max_workers=min(workers, len(source_rows) or 1)) as pool:
        futures = {pool.submit(_evaluate_one, sample, row): row for row in source_rows}
        for future in as_completed(futures):
            rows.append(future.result())
    rows.sort(key=lambda row: int(row["question_idx"]))
    common.validate_results(rows, len(source_rows))
    common.write_conversation_results(rows, results_dir, sample_id)
    by_category = {}
    for category in sorted(CATEGORIES):
        category_rows = [row for row in rows if int(row["category"]) == category]
        if category_rows:
            by_category[category] = round(
                100 * sum(float(row["reward"]) for row in category_rows) / len(category_rows),
                4,
            )
    print(
        f"[{sample_id}] n={len(rows)} scores={by_category} "
        f"elapsed={time.time() - started:.1f}s",
        flush=True,
    )
    return rows


def _comparison(rows: list[dict]) -> dict:
    result = {}
    for category in (*sorted(CATEGORIES), "overall"):
        subset = rows if category == "overall" else [
            row for row in rows if int(row["category"]) == category
        ]
        source = sum(float(row["source_reward"]) for row in subset) / len(subset)
        rerun = sum(float(row["reward"]) for row in subset) / len(subset)
        result[str(category)] = {
            "rows": len(subset),
            "source_gaama_prompt_percent": round(100 * source, 6),
            "mem0_original_prompt_percent": round(100 * rerun, 6),
            "delta_percentage_points": round(100 * (rerun - source), 6),
            "full_credit_rows": sum(float(row["reward"]) == 1.0 for row in subset),
            "zero_credit_rows": sum(float(row["reward"]) == 0.0 for row in subset),
            "changed_rewards": sum(
                abs(float(row["reward"]) - float(row["source_reward"])) > 1e-12
                for row in subset
            ),
            "answer_words": common._stats([int(row["answer_words"]) for row in subset]),
        }
    return result


def _combined_summary(rows: list[dict], cat1_run: Path) -> tuple[dict, dict]:
    cat1_rows = []
    for sample_id in sorted({row["sample_id"] for row in rows}):
        cat1_rows.extend(common.jsonl_read(common.audit_path(cat1_run / "results", sample_id)))
    common.validate_results(cat1_rows, common.EXPECTED_CATEGORY_COUNTS[1])
    combined = cat1_rows + rows
    validation = common.validate_results(combined, common.EXPECTED_TOTAL)
    if validation["category_counts"] != common.EXPECTED_CATEGORY_COUNTS:
        raise ValueError(f"Combined category counts differ: {validation['category_counts']}")
    summary = common.agg.table3_row(combined, "Mem0 original answer prompt")
    return summary, validation


def main() -> int:
    parser = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    parser.add_argument("--dataset", default=str(common._LOCOMO_DIR / "locomo10.json"))
    parser.add_argument(
        "--source-run",
        default=str(here / "data" / "results" / "mem0_gpt4omini_top50_parity_2026-10-04"),
    )
    parser.add_argument(
        "--cat1-run",
        default=str(here / "data" / "results" / "mem0_cat1_original_prompt_2026-10-04"),
    )
    parser.add_argument(
        "--run-dir",
        default=str(here / "data" / "results" / "mem0_cat234_original_prompt_2026-10-04"),
    )
    parser.add_argument("--eval-workers", type=int, default=20)
    args = parser.parse_args()

    common.ensure_openai_key()
    common.assert_gaama_protocol()
    dataset_path = Path(args.dataset).resolve()
    source_run = Path(args.source_run).resolve()
    cat1_run = Path(args.cat1_run).resolve()
    run_dir = Path(args.run_dir).resolve()
    results_dir = run_dir / "results"
    usage_dir = run_dir / "usage"
    results_dir.mkdir(parents=True, exist_ok=True)
    usage_dir.mkdir(parents=True, exist_ok=True)
    common.enable_full_log(run_dir / "full.log")
    common.USAGE.patch()

    source_manifest_path = source_run / "manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if source_manifest.get("dataset_sha256") != common.sha256(dataset_path):
        raise RuntimeError("Source run dataset differs from this run")
    mem0 = source_manifest.get("mem0", {})
    if mem0.get("top_k") != 50:
        raise RuntimeError("Source run is not the validated Mem0 top-50 run")
    cat1_manifest_path = cat1_run / "manifest.json"
    if not cat1_manifest_path.exists():
        raise FileNotFoundError(f"Missing completed Cat-1 manifest: {cat1_manifest_path}")

    manifest = common.manifest_base(run_dir, dataset_path, args)
    manifest.update(
        {
            "system": SYSTEM_NAME,
            "runner_sha256": common.sha256(Path(__file__)),
            "source_run": str(source_run),
            "source_manifest_sha256": common.sha256(source_manifest_path),
            "cat1_run": str(cat1_run),
            "cat1_manifest_sha256": common.sha256(cat1_manifest_path),
            "categories": sorted(CATEGORIES),
            "expected_rows": EXPECTED_TOTAL,
            "retrieval_reused": True,
            "frozen_context_round_trip": "required byte-exact",
            "answer_prompt": {
                "name": prompt_runner.PROMPT_NAME,
                "sha256": common.sha256(prompt_runner.PROMPT_PATH),
                "source": "Mem0 paper Appendix A.2, page 19",
                "speaker_assignment": "grammatical-subject heuristic over frozen conversation-level memories",
            },
            "controlled_variables": {
                "model": common.LLM_MODEL,
                "temperature": 0,
                "answer_max_tokens": 512,
                "word_budget": common.WORD_BUDGET,
                "judge": "GAAMA fractional coverage judge (unchanged)",
            },
        }
    )
    manifest["source_sha256"]["answer_prompt"] = common.sha256(prompt_runner.PROMPT_PATH)
    common.json_write(run_dir / "manifest.json", manifest)

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    all_rows = []
    for sample in dataset:
        all_rows.extend(
            _evaluate_sample(sample, source_run / "results", results_dir, args.eval_workers)
        )

    validation = common.validate_results(all_rows, EXPECTED_TOTAL)
    if validation["category_counts"] != EXPECTED_COUNTS:
        raise ValueError(f"Unexpected category counts: {validation['category_counts']}")
    comparison = _comparison(all_rows)
    summary = common.agg.table3_row(all_rows, SYSTEM_NAME)
    combined_summary, combined_validation = _combined_summary(all_rows, cat1_run)
    common.json_write(results_dir / "summary.json", summary)
    common.json_write(results_dir / "validation.json", validation)
    common.json_write(results_dir / "comparison_to_gaama_prompt.json", comparison)
    common.json_write(results_dir / "combined_all_categories_summary.json", combined_summary)
    common.json_write(results_dir / "combined_all_categories_validation.json", combined_validation)
    usage = common.save_usage(usage_dir / "combined.json")
    print(f"Categories 2-4: {summary}", flush=True)
    print(f"Comparison: {comparison}", flush=True)
    print(f"Combined all categories: {combined_summary}", flush=True)
    print(f"Usage: ${usage['estimated_total_cost_usd']:.6f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
