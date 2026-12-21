"""Evaluate frozen Mem0 Cat-1 retrieval with Mem0's published answer prompt.

This is a prompt ablation, not a paper-reproduction run. It reuses the exact
ranked candidates from the validated top-50 Cat-1 rerun, applies the same
1,000-word whole-item trim, and retains GAAMA's fractional judge. Only answer
generation and the two-speaker presentation required by the Mem0 prompt change.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import locomo_parity_common as common
from common import gaama_bridge as gb
from gaama.infra.prompt_loader import load_prompt

import locomo_eval


CAT1 = 1
EXPECTED_CAT1 = common.EXPECTED_CATEGORY_COUNTS[CAT1]
PROMPT_NAME = "mem0_locomo_original_answer"
PROMPT_PATH = common._REPO_ROOT / "gaama" / "prompts" / f"{PROMPT_NAME}.md"


def _speaker_owner(memory: str, speaker_1: str, speaker_2: str) -> int:
    """Attribute a self-contained Mem0 fact to its grammatical subject."""
    text = memory.strip().casefold()
    names = [speaker_1.strip().casefold(), speaker_2.strip().casefold()]
    for index, name in enumerate(names):
        if re.match(rf"^(?:user's name is\s+)?{re.escape(name)}(?:\b|'s\b)", text):
            return index
    positions = [text.find(name) if name else -1 for name in names]
    present = [index for index, position in enumerate(positions) if position >= 0]
    if len(present) == 1:
        return present[0]
    if len(present) == 2:
        return min(present, key=lambda index: positions[index])
    # The parity index has no speaker metadata. Keep unattributed facts in the
    # first speaker's section rather than duplicate or discard retrieval evidence.
    return 0


def _format_memories(memories: list[str]) -> str:
    return "\n".join(f"- {memory}" for memory in memories) or "(No retrieved memories)"


def _build_prompt(sample: dict, ranked_texts: list[str]) -> tuple[str, dict]:
    pack, payload_words = common.trimmed_pack(ranked_texts)
    speaker_1 = str(sample["conversation"]["speaker_a"])
    speaker_2 = str(sample["conversation"]["speaker_b"])
    grouped: list[list[str]] = [[], []]
    for memory in pack.episodes:
        grouped[_speaker_owner(memory, speaker_1, speaker_2)].append(memory)
    prompt = load_prompt(
        PROMPT_NAME,
        {
            "speaker_1_user_id": speaker_1,
            "speaker_1_memories": _format_memories(grouped[0]),
            "speaker_2_user_id": speaker_2,
            "speaker_2_memories": _format_memories(grouped[1]),
            "question": "{{question}}",
        },
    )
    return prompt, {
        "payload_words": payload_words,
        "retrieved_items_after_trim": len(pack.episodes),
        "speaker_1_items": len(grouped[0]),
        "speaker_2_items": len(grouped[1]),
        "retrieved_memory": pack.to_text(include_citations=False).strip(),
    }


def _evaluate_one(sample: dict, source: dict, retries: int = 3) -> dict:
    sample_id = sample["sample_id"]
    ranked = list(source.get("retrieved_candidates") or [])
    if not ranked:
        raise ValueError(f"Missing frozen candidates for {sample_id}:{source['question_idx']}")
    prompt_template, context = _build_prompt(sample, ranked)
    if context["retrieved_memory"] != str(source.get("retrieved_memory", "")):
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
                    "category": CAT1,
                    "question_type": "cat1",
                    "question": source["question"],
                    "answer": source["answer"],
                    "hypothesis": hypothesis,
                    "reward": judged["reward"],
                    "justification": justification,
                    "retrieved_memory": context["retrieved_memory"],
                    "retrieved_words": context["payload_words"],
                    "rendered_context_words": len(context["retrieved_memory"].split()),
                    "retrieved_items_after_trim": context["retrieved_items_after_trim"],
                    "retrieved_items_raw": len(ranked),
                    "retrieved_words_raw": sum(len(text.split()) for text in ranked),
                    "retrieved_candidates": ranked,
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


def _source_rows(source_results: Path, sample_id: str) -> list[dict]:
    rows = common.jsonl_read(common.audit_path(source_results, sample_id))
    rows = [row for row in rows if int(row.get("category", 0)) == CAT1]
    common.validate_results(rows, len(rows))
    return sorted(rows, key=lambda row: int(row["question_idx"]))


def _evaluate_sample(
    sample: dict,
    source_results: Path,
    results_dir: Path,
    workers: int,
) -> list[dict]:
    sample_id = sample["sample_id"]
    source_rows = _source_rows(source_results, sample_id)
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
    mean = sum(float(row["reward"]) for row in rows) / max(1, len(rows))
    print(
        f"[{sample_id}] Cat-1 n={len(rows)} reward={mean:.4f} "
        f"answer_words={sum(row['answer_words'] for row in rows) / max(1, len(rows)):.2f} "
        f"elapsed={time.time() - started:.1f}s",
        flush=True,
    )
    return rows


def _comparison(rows: list[dict]) -> dict:
    source_mean = sum(float(row["source_reward"]) for row in rows) / len(rows)
    rerun_mean = sum(float(row["reward"]) for row in rows) / len(rows)
    answer_words = [int(row["answer_words"]) for row in rows]
    full_credit = sum(float(row["reward"]) == 1.0 for row in rows)
    source_full_credit = sum(float(row["source_reward"]) == 1.0 for row in rows)
    return {
        "rows": len(rows),
        "source_gaama_prompt_percent": round(100 * source_mean, 6),
        "mem0_original_prompt_percent": round(100 * rerun_mean, 6),
        "delta_percentage_points": round(100 * (rerun_mean - source_mean), 6),
        "full_credit_rows": full_credit,
        "source_full_credit_rows": source_full_credit,
        "zero_credit_rows": sum(float(row["reward"]) == 0.0 for row in rows),
        "source_zero_credit_rows": sum(float(row["source_reward"]) == 0.0 for row in rows),
        "answer_words": common._stats(answer_words),
        "answers_over_6_words": sum(words > 6 for words in answer_words),
        "changed_rewards": sum(
            abs(float(row["reward"]) - float(row["source_reward"])) > 1e-12 for row in rows
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    parser.add_argument("--dataset", default=str(common._LOCOMO_DIR / "locomo10.json"))
    parser.add_argument(
        "--source-run",
        default=str(here / "data" / "results" / "mem0_cat1_top50_parity_rerun_2026-10-04"),
    )
    parser.add_argument(
        "--run-dir",
        default=str(here / "data" / "results" / "mem0_cat1_original_prompt_2026-10-04"),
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

    source_manifest_path = source_run / "manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if source_manifest.get("dataset_sha256") != common.sha256(dataset_path):
        raise RuntimeError("Source run dataset differs from this run")
    if source_manifest.get("category") != CAT1:
        raise RuntimeError("Source run is not the validated Cat-1 rerun")

    manifest = common.manifest_base(run_dir, dataset_path, args)
    manifest.update(
        {
            "system": "Mem0 Cat-1 original-answer-prompt ablation",
            "runner_sha256": common.sha256(Path(__file__)),
            "source_run": str(source_run),
            "source_manifest_sha256": common.sha256(source_manifest_path),
            "source_store_identity": source_manifest.get("source_store_identity"),
            "category": CAT1,
            "expected_rows": EXPECTED_CAT1,
            "retrieval_reused": True,
            "answer_prompt": {
                "name": PROMPT_NAME,
                "sha256": common.sha256(PROMPT_PATH),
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
    # manifest_base records GAAMA's default prompt; replace that hash for this ablation.
    manifest["source_sha256"]["answer_prompt"] = common.sha256(PROMPT_PATH)
    common.json_write(run_dir / "manifest.json", manifest)

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    all_rows = []
    for sample in dataset:
        all_rows.extend(
            _evaluate_sample(sample, source_run / "results", results_dir, args.eval_workers)
        )
    validation = common.validate_results(all_rows, EXPECTED_CAT1)
    if validation["category_counts"] != {1: EXPECTED_CAT1, 2: 0, 3: 0, 4: 0}:
        raise ValueError(f"Unexpected category counts: {validation['category_counts']}")
    comparison = _comparison(all_rows)
    summary = {
        "system": "Mem0 Cat-1 original-answer-prompt ablation",
        "category": CAT1,
        "N": len(all_rows),
        "mean_reward": round(sum(float(row["reward"]) for row in all_rows) / len(all_rows), 9),
        "percent": comparison["mem0_original_prompt_percent"],
    }
    common.json_write(results_dir / "summary.json", summary)
    common.json_write(results_dir / "validation.json", validation)
    common.json_write(results_dir / "comparison_to_gaama_prompt.json", comparison)
    usage = common.save_usage(usage_dir / "combined.json")
    print(f"Summary: {summary}", flush=True)
    print(f"Comparison: {comparison}", flush=True)
    print(f"Usage: ${usage['estimated_total_cost_usd']:.6f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
