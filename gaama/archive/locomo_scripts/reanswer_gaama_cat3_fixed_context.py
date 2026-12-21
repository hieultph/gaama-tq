"""Re-answer LoCoMo Cat3 from GAAMA's frozen pass-1 retrieval contexts.

The GRAFT pass-1 JSONL files omit rendered memory text, but each run_log.json
retains the complete ranked node IDs and scores. This utility reconstructs the
exact MemoryPack from those saved rankings and the corresponding conversation
database, applies GAAMA's 1,000-word payload trim, verifies the rendered word
count against the original run, and only then re-runs answer generation and the
fractional-coverage judge.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai import OpenAI


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
GRAFT_ROOT = HERE / "data" / "graft_react"
ANSWER_PROMPT_PATH = REPO_ROOT / "gaama" / "prompts" / "answer_from_memory.md"
MODEL = "gpt-4o-mini"
MAX_MEMORY_WORDS = 1000
BUDGET = {"facts": 60, "reflections": 20, "skills": 5, "episodes": 80}
CATEGORIES = ("facts", "reflections", "skills", "episodes")
KIND_TO_CATEGORY = {
    "fact": "facts",
    "reflection": "reflections",
    "skill": "skills",
    "episode": "episodes",
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _node_content(payload: dict[str, Any], kind: str) -> str:
    if kind == "fact":
        return str(payload.get("fact_text") or "").strip()
    if kind == "reflection":
        return str(payload.get("reflection_text") or "").strip()
    if kind == "skill":
        return str(payload.get("skill_description") or payload.get("name") or "").strip()
    if kind == "episode":
        return str(payload.get("summary") or "").strip()
    return ""


def _trim(items: dict[str, list[str]], scores: dict[str, list[float]]) -> None:
    word_counts = {cat: [len(text.split()) for text in items[cat]] for cat in CATEGORIES}
    total_budget = sum(BUDGET.values())

    def total_words() -> int:
        return sum(sum(word_counts[cat]) for cat in CATEGORIES)

    while total_words() > MAX_MEMORY_WORDS:
        non_empty = [cat for cat in CATEGORIES if items[cat]]
        if not non_empty:
            break
        current_total = total_words() or 1
        worst_cat = max(
            non_empty,
            key=lambda cat: (sum(word_counts[cat]) / current_total) / (BUDGET[cat] / total_budget),
        )
        if worst_cat == "episodes" and scores["episodes"]:
            index = min(range(len(scores["episodes"])), key=lambda i: scores["episodes"][i])
        else:
            index = len(items[worst_cat]) - 1
        items[worst_cat].pop(index)
        word_counts[worst_cat].pop(index)
        if scores[worst_cat]:
            scores[worst_cat].pop(index)


def _render(items: dict[str, list[str]]) -> str:
    headings = {
        "facts": "## Facts",
        "reflections": "## Reflections",
        "skills": "## Skills",
        "episodes": "## Episodes (in temporal order)",
    }
    lines: list[str] = []
    for cat in CATEGORIES:
        if not items[cat]:
            continue
        lines.append(headings[cat])
        lines.extend(f"- {text}" for text in items[cat])
        lines.append("")
    return "\n".join(lines).strip()


def _reconstruct_context(db_path: Path, ranked: list[dict[str, Any]]) -> str:
    node_ids = [str(row["node_id"]) for row in ranked]
    placeholders = ",".join("?" for _ in node_ids)
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            f"SELECT node_id, node_class, payload FROM nodes WHERE node_id IN ({placeholders})",
            node_ids,
        ).fetchall()
    by_id = {str(node_id): (str(node_class), json.loads(payload)) for node_id, node_class, payload in rows}
    missing = [node_id for node_id in node_ids if node_id not in by_id]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} frozen nodes in {db_path}: {missing[:3]}")

    items = {cat: [] for cat in CATEGORIES}
    scores = {cat: [] for cat in CATEGORIES}
    for saved in ranked:
        node_id = str(saved["node_id"])
        node_class, payload = by_id[node_id]
        kind = str(payload.get("kind") or node_class).strip().lower()
        cat = KIND_TO_CATEGORY.get(kind)
        if not cat:
            continue
        content = _node_content(payload, kind)
        if not content:
            continue
        items[cat].append(content)
        scores[cat].append(float(saved.get("score") or 0.0))

    _trim(items, scores)
    return _render(items)


def _load_frozen_rows() -> list[dict[str, Any]]:
    frozen: list[dict[str, Any]] = []
    for conv_dir in sorted(GRAFT_ROOT.glob("conv-*")):
        run_log = json.loads((conv_dir / "run_log.json").read_text(encoding="utf-8"))
        originals = {
            int(row["question_idx"]): row
            for row in _read_jsonl(conv_dir / "pass1_baseline.jsonl")
            if row.get("question_type") == "cat3_inference"
        }
        for saved in run_log["pass1"]:
            if saved.get("question_type") != "cat3_inference":
                continue
            question_idx = int(saved["question_idx"])
            original = originals[question_idx]
            context = _reconstruct_context(conv_dir / "locomo_memory.sqlite", saved["retrieved_ranked"])
            rendered_words = len(context.split())
            expected_words = int(saved["retrieved_words"])
            if rendered_words != expected_words:
                raise RuntimeError(
                    f"Frozen context mismatch for {conv_dir.name}:{question_idx}: "
                    f"reconstructed={rendered_words}, original={expected_words}"
                )
            frozen.append(
                {
                    "sample_id": conv_dir.name,
                    "question_idx": question_idx,
                    "category": 3,
                    "question_type": "cat3_inference",
                    "question": str(saved["question"]),
                    "answer": str(saved["answer"]),
                    "original_hypothesis": str(original["hypothesis"]),
                    "original_reward": float(original["reward"]),
                    "retrieved_memory": context,
                    "retrieved_words": rendered_words,
                    "retrieved_sha256": hashlib.sha256(context.encode("utf-8")).hexdigest(),
                }
            )
    frozen.sort(key=lambda row: (row["sample_id"], row["question_idx"]))
    if len(frozen) != 96:
        raise RuntimeError(f"Expected 96 Cat3 rows, reconstructed {len(frozen)}")
    return frozen


class CompletionClient:
    def __init__(self) -> None:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set in this process")
        self.client = OpenAI(api_key=api_key)
        self.lock = threading.Lock()
        self.usage = {
            "calls": 0,
            "prompt_tokens": 0,
            "cached_prompt_tokens": 0,
            "completion_tokens": 0,
            "models": {},
        }

    def complete(self, prompt: str, max_tokens: int) -> str:
        delay = 1.0
        for attempt in range(40):
            try:
                response = self.client.chat.completions.create(
                    model=MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    max_completion_tokens=max_tokens,
                    temperature=0,
                )
                usage = response.usage
                model = response.model or MODEL
                cached = 0
                if usage and usage.prompt_tokens_details:
                    cached = int(usage.prompt_tokens_details.cached_tokens or 0)
                with self.lock:
                    self.usage["calls"] += 1
                    self.usage["prompt_tokens"] += int(usage.prompt_tokens or 0) if usage else 0
                    self.usage["cached_prompt_tokens"] += cached
                    self.usage["completion_tokens"] += int(usage.completion_tokens or 0) if usage else 0
                    models = self.usage["models"]
                    models[model] = models.get(model, 0) + 1
                return (response.choices[0].message.content or "").strip()
            except Exception as exc:
                message = str(exc)
                if "429" not in message and "rate_limit" not in message.lower():
                    raise
                match = re.search(r"try again in ([0-9.]+)(ms|s)", message)
                if match:
                    wait = float(match.group(1))
                    if match.group(2) == "ms":
                        wait /= 1000
                else:
                    wait = delay
                    delay = min(delay * 2, 30)
                print(f"rate limited on attempt {attempt + 1}; waiting {wait:.2f}s", flush=True)
                time.sleep(min(max(wait, 0.4), 30) + 0.3)
        raise RuntimeError("OpenAI retries exhausted")


def _answer_prompt(template: str, question: str, memory: str) -> str:
    return template.replace("{{query}}", question).replace("{{memory_text}}", memory)


def _judge_prompt(question: str, answer: str, hypothesis: str) -> str:
    return (
        "You are an evaluator. Given a question, a correct reference answer, and a "
        "generated response (hypothesis), determine what fraction of the reference answer "
        "is present in the generated response.\n\n"
        "IMPORTANT: Only check whether the key facts from the reference answer appear in "
        "the generated response. Do NOT penalize the response for containing extra "
        "information, additional details, or tangential content beyond the reference answer. "
        "The ONLY thing that matters is whether the reference answer's key facts are covered.\n\n"
        "Scoring guidelines:\n"
        "- 1.0: All key facts and details from the reference answer are present in the "
        "generated response (even if the response also contains extra information).\n"
        "- 0.0: None of the key facts from the reference answer appear in the generated "
        "response.\n"
        "- Between 0.0 and 1.0: Some key facts from the reference answer are present. "
        "Score = (number of reference answer key facts found) / (total key facts in "
        "the reference answer). For example, if the answer has 3 key facts and 2 are found "
        "in the response, score = 0.67.\n\n"
        "You MUST respond in the following JSON format (no markdown, no extra text):\n"
        '{"reward": <float between 0.0 and 1.0>, "justification": "<brief explanation '
        'of which reference answer facts are present and which are missing>"}\n\n'
        f"Question: {question}\n\n"
        f"Correct Reference Answer: {answer}\n\n"
        f"Generated Response: {hypothesis}\n\n"
        "Evaluate ONLY the coverage of the reference answer's facts. Do NOT reduce the "
        "score for extra information. Respond with the JSON only."
    )


def _judge(client: CompletionClient, question: str, answer: str, hypothesis: str) -> dict[str, Any]:
    prompt = _judge_prompt(question, answer, hypothesis)
    last_raw = ""
    last_error = ""
    for attempt in range(3):
        if attempt:
            prompt = (
                "Your previous response could not be parsed as valid JSON.\n\n"
                f"Error: {last_error}\n\nYour previous output:\n{last_raw[:500]}\n\n"
                "Please return ONLY valid JSON with no markdown fences, no extra text.\n"
                'Required format: {"reward": <float 0.0-1.0>, "justification": "<brief explanation>"}'
            )
        raw = client.complete(prompt, max_tokens=400).strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*\n?", "", raw)
            raw = re.sub(r"\n?```\s*$", "", raw).strip()
        try:
            parsed = json.loads(raw)
            reward = max(0.0, min(1.0, float(parsed.get("reward", 0.0))))
            return {"reward": round(reward, 2), "justification": str(parsed.get("justification", ""))}
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            last_raw = raw
            last_error = str(exc)
    return {"reward": 0.0, "justification": f"Judge failed after 3 attempts: {last_error}"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = _load_frozen_rows()
    original_mean = sum(row["original_reward"] for row in rows) / len(rows)
    print(
        f"validated {len(rows)} frozen GAAMA Cat3 contexts; "
        f"original mean={100 * original_mean:.4f}; "
        f"words={sum(r['retrieved_words'] for r in rows) / len(rows):.2f} mean",
        flush=True,
    )

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": str(GRAFT_ROOT.resolve()),
        "scope": "cat3_inference",
        "n": len(rows),
        "model": MODEL,
        "temperature": 0,
        "answer_prompt": str(ANSWER_PROMPT_PATH.resolve()),
        "judge": "locomo_eval.py::_compute_hypothesis_reward (reproduced verbatim)",
        "max_memory_words": MAX_MEMORY_WORDS,
        "fixed_context": True,
        "all_rendered_word_counts_match_original": True,
        "validate_only": args.validate_only,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if args.validate_only:
        (args.output_dir / "frozen_contexts.jsonl").write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
            encoding="utf-8",
        )
        print("validation only; no API calls made", flush=True)
        return

    template = ANSWER_PROMPT_PATH.read_text(encoding="utf-8")
    client = CompletionClient()

    def evaluate(source: dict[str, Any]) -> dict[str, Any]:
        hypothesis = client.complete(
            _answer_prompt(template, source["question"], source["retrieved_memory"]),
            max_tokens=512,
        )
        judged = _judge(client, source["question"], source["answer"], hypothesis)
        return {
            **source,
            "hypothesis": hypothesis,
            "reward": judged["reward"],
            "justification": judged["justification"],
            "delta": round(float(judged["reward"]) - float(source["original_reward"]), 4),
        }

    completed: list[dict[str, Any]] = []
    started = time.time()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(evaluate, row) for row in rows]
        for index, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            completed.append(result)
            if index % 10 == 0 or index == len(futures):
                print(f"completed {index}/{len(futures)} ({time.time() - started:.1f}s)", flush=True)

    completed.sort(key=lambda row: (row["sample_id"], row["question_idx"]))
    repeat_mean = sum(float(row["reward"]) for row in completed) / len(completed)
    summary = {
        "system": "GAAMA Cat3 fixed-context repeat",
        "n": len(completed),
        "original_percent": 100 * original_mean,
        "repeat_percent": 100 * repeat_mean,
        "delta_pp": 100 * (repeat_mean - original_mean),
        "improved": sum(1 for row in completed if row["delta"] > 0),
        "regressed": sum(1 for row in completed if row["delta"] < 0),
        "unchanged": sum(1 for row in completed if row["delta"] == 0),
        "usage": client.usage,
    }
    (args.output_dir / "results.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in completed) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
