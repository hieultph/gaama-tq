"""Shared controls for LoCoMo baselines evaluated under GAAMA's protocol."""
from __future__ import annotations

import atexit
import hashlib
import inspect
import json
import os
import statistics
import sys
import threading
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

_HERE = Path(__file__).resolve().parent
_LOCOMO_DIR = _HERE.parent
_REPO_ROOT = _LOCOMO_DIR.parents[2]
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from common import aggregate as agg  # noqa: E402
from common import gaama_bridge as gb  # noqa: E402
from gaama.core import RetrievalBudget  # noqa: E402

CATEGORIES = {1, 2, 3, 4}
EXPECTED_CATEGORY_COUNTS = {1: 282, 2: 321, 3: 96, 4: 841}
EXPECTED_TOTAL = sum(EXPECTED_CATEGORY_COUNTS.values())
LLM_MODEL = "gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-3-small"
WORD_BUDGET = 1000


def ensure_openai_key() -> None:
    """Import a newly set Windows user key into this process without logging it."""
    if os.environ.get("OPENAI_API_KEY"):
        return
    if os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
                value, _kind = winreg.QueryValueEx(key, "OPENAI_API_KEY")
            if value:
                os.environ["OPENAI_API_KEY"] = str(value)
        except OSError:
            pass
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is unavailable in the process and Windows user environment.")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def json_equivalent(left: Any, right: Any) -> bool:
    """Compare values as JSON, normalizing object keys as persistence does."""
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def jsonl_read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def jsonl_write(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def audit_path(results_dir: Path, sample_id: str) -> Path:
    return results_dir / "_audit" / f"{sample_id}.jsonl"


def reusable_audit_rows(results_dir: Path, sample_id: str, expected_total: int) -> list[dict]:
    """Load resumable rows only from the full-fidelity audit artifact."""
    rows = jsonl_read(audit_path(results_dir, sample_id))
    if len(rows) != expected_total:
        return []
    validate_results(rows, expected_total)
    return rows


def write_conversation_results(rows: Sequence[dict], results_dir: Path, sample_id: str) -> None:
    """Write full audit rows plus the exact GAAMA-compatible result schema."""
    jsonl_write(audit_path(results_dir, sample_id), rows)
    agg.write_conversation(list(rows), results_dir, sample_id)


def manifest_base(run_dir: Path, dataset_path: Path, args: Any) -> dict:
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir.resolve()),
        "dataset": str(dataset_path.resolve()),
        "dataset_sha256": sha256(dataset_path),
        "models": {"llm": LLM_MODEL, "embedding": EMBEDDING_MODEL},
        "evaluation": {
            "categories": sorted(CATEGORIES),
            "expected_category_counts": {str(key): value for key, value in EXPECTED_CATEGORY_COUNTS.items()},
            "expected_total": EXPECTED_TOTAL,
            "word_budget_payload": WORD_BUDGET,
            "answer_temperature": 0,
            "answer_max_tokens": 512,
            "judge_temperature": 0,
            "judge_max_tokens": 400,
            "judge_failure_policy": "retry_then_fail_run",
        },
        "arguments": vars(args),
        "source_sha256": {
            "answer_prompt": sha256(_REPO_ROOT / "gaama" / "prompts" / "answer_from_memory.md"),
            "judge_and_harness": sha256(_LOCOMO_DIR / "locomo_eval.py"),
            "gaama_bridge": sha256(_HERE / "common" / "gaama_bridge.py"),
            "gaama_config": sha256(_LOCOMO_DIR / "config.py"),
        },
    }


def assert_gaama_protocol() -> None:
    import config as locomo_config
    from gaama.services.answer_from_memory import answer_from_memory

    expected = {
        "word_budget": WORD_BUDGET,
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
        raise RuntimeError(f"GAAMA protocol drift: expected {expected}, found {actual}")
    if gb.MAX_MEMORY_WORDS != WORD_BUDGET or gb.EVAL_MODEL != LLM_MODEL:
        raise RuntimeError("GAAMA bridge constants differ from the LoCoMo protocol.")


def sorted_sessions(sample: dict) -> list[tuple[int, list[dict], str]]:
    conversation = sample["conversation"]
    sessions = []
    for key, turns in conversation.items():
        if not key.startswith("session_") or key.endswith("_date_time") or not isinstance(turns, list):
            continue
        index = int(key.split("_")[1])
        date = conversation.get(f"session_{index}_date_time") or conversation.get(f"session_{index}_date") or ""
        sessions.append((index, turns, date))
    sessions.sort(key=lambda item: item[0])
    return sessions


def turn_content(turn: dict, date: str) -> str:
    speaker = turn.get("speaker", "user")
    text = turn.get("text", "")
    return f"[{date}] {speaker}: {text}" if date else f"{speaker}: {text}"


def turn_documents(sample: dict) -> list[str]:
    return [
        turn_content(turn, date)
        for _index, turns, date in sorted_sessions(sample)
        for turn in turns
        if turn.get("text")
    ]


def questions(sample: dict, max_questions: int = 0) -> list[tuple[int, dict]]:
    rows = [
        (idx, qa)
        for idx, qa in enumerate(sample.get("qa", []))
        if qa.get("category") in CATEGORIES and qa.get("answer")
    ]
    return rows[:max_questions] if max_questions else rows


def trimmed_pack(ranked_texts: Sequence[str]):
    pack = gb._le._trim_memory_pack(
        gb.build_pack(ranked_texts), WORD_BUDGET, budget=RetrievalBudget()
    )
    payload_words = sum(
        len(text.split())
        for category in ("facts", "reflections", "episodes")
        for text in getattr(pack, category)
    )
    return pack, payload_words


def evaluate_ranked(
    sample_id: str,
    question_idx: int,
    qa: dict,
    ranked_texts: Sequence[str],
    *,
    retries: int = 3,
) -> dict:
    """Evaluate one row and refuse silent answer/judge failures."""
    _pack, payload_words = trimmed_pack(ranked_texts)
    last_problem = ""
    for attempt in range(1, retries + 1):
        try:
            row = gb.eval_question(
                sample_id,
                question_idx,
                int(qa["category"]),
                f"cat{qa['category']}",
                qa["question"],
                str(qa["answer"]),
                ranked_texts,
            )
        except Exception as exc:  # noqa: BLE001
            last_problem = f"{type(exc).__name__}: {exc}"
            if attempt == retries:
                raise
            continue
        justification = str(row.get("justification", ""))
        hypothesis = str(row.get("hypothesis", "")).strip()
        if justification.startswith(("LLM judge failed", "JSON parse failed")):
            last_problem = justification
            continue
        if not hypothesis or hypothesis == "(No answer generated)":
            last_problem = "empty answer generation"
            continue
        row["retrieved_words"] = payload_words
        row["rendered_context_words"] = len(str(row.get("retrieved_memory", "")).split())
        row["evaluation_attempts"] = attempt
        return row
    raise RuntimeError(f"Unresolved answer/judge failure for {sample_id}:{question_idx}: {last_problem}")


def validate_results(rows: Sequence[dict], expected_total: int | None = None) -> dict:
    if expected_total is not None and len(rows) != expected_total:
        raise ValueError(f"Expected {expected_total} rows, found {len(rows)}")
    keys = [(str(row.get("sample_id")), int(row.get("question_idx", -1))) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate (sample_id, question_idx) result keys detected")
    counts = {category: 0 for category in sorted(CATEGORIES)}
    payload_counts = []
    rendered_counts = []
    retrieved_items = []
    retry_rows = 0
    for row in rows:
        category = int(row.get("category", 0))
        if category not in CATEGORIES:
            raise ValueError(f"Unexpected category: {category}")
        counts[category] += 1
        reward = float(row.get("reward", -1))
        if not 0.0 <= reward <= 1.0:
            raise ValueError(f"Invalid reward for {row.get('sample_id')}:{row.get('question_idx')}: {reward}")
        hypothesis = str(row.get("hypothesis", "")).strip()
        justification = str(row.get("justification", ""))
        if not hypothesis or hypothesis == "(No answer generated)":
            raise ValueError("Empty hypothesis detected")
        if justification.startswith(("LLM judge failed", "JSON parse failed")):
            raise ValueError("Unresolved judge failure detected")
        payload = int(row.get("retrieved_words", -1))
        if payload < 0 or payload > WORD_BUDGET:
            raise ValueError(f"Payload word count outside budget: {payload}")
        payload_counts.append(payload)
        rendered_counts.append(int(row.get("rendered_context_words", 0)))
        retrieved_items.append(int(row.get("retrieved_items_after_trim", 0)))
        retry_rows += int(row.get("evaluation_attempts", 1) > 1)
    return {
        "rows": len(rows),
        "category_counts": counts,
        "payload_words": _stats(payload_counts),
        "rendered_context_words": _stats(rendered_counts),
        "retrieved_items_after_trim": _stats(retrieved_items),
        "rows_requiring_answer_or_judge_retry": retry_rows,
    }


def _stats(values: Sequence[int | float]) -> dict:
    if not values:
        return {"min": 0, "mean": 0, "median": 0, "max": 0}
    return {
        "min": min(values),
        "mean": round(statistics.mean(values), 6),
        "median": round(statistics.median(values), 6),
        "max": max(values),
    }


def finalize_results(all_results: list[dict], results_dir: Path, system_name: str) -> tuple[dict, dict]:
    validation = validate_results(all_results, EXPECTED_TOTAL)
    if validation["category_counts"] != EXPECTED_CATEGORY_COUNTS:
        raise ValueError(f"Category counts differ from protocol: {validation['category_counts']}")
    row = agg.print_report(all_results, system_name)
    agg.save_summary(row, results_dir, system_name)
    json_write(results_dir / "validation.json", validation)
    return row, validation


def usage_delta(after: dict, before: dict) -> dict:
    result = {}
    for key in ("calls", "prompt_tokens", "cached_prompt_tokens", "completion_tokens", "reasoning_tokens", "embedding_calls", "embedding_tokens", "errors"):
        result[key] = int(after.get(key, 0)) - int(before.get(key, 0))
    result["models"] = {
        model: int(count) - int(before.get("models", {}).get(model, 0))
        for model, count in after.get("models", {}).items()
        if int(count) - int(before.get("models", {}).get(model, 0))
    }
    return result


def estimated_cost(usage: dict) -> float:
    prompt = int(usage.get("prompt_tokens", 0))
    cached = min(prompt, int(usage.get("cached_prompt_tokens", 0)))
    completion = int(usage.get("completion_tokens", 0))
    embedding = int(usage.get("embedding_tokens", 0))
    return round(
        (prompt - cached) / 1_000_000 * 0.15
        + cached / 1_000_000 * 0.075
        + completion / 1_000_000 * 0.60
        + embedding / 1_000_000 * 0.02,
        6,
    )


class OpenAIUsageTracker:
    """Process-wide OpenAI SDK meter separated by sample and phase."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tls = threading.local()
        self._usage: dict[str, dict[str, dict]] = {}
        self._patched = False

    @contextmanager
    def scope(
        self,
        sample_id: str,
        *,
        chat_phase: str = "unassigned_chat",
        embedding_phase: str = "unassigned_embeddings",
    ) -> Iterator[None]:
        previous = (
            getattr(self._tls, "sample_id", None),
            getattr(self._tls, "chat_phase", None),
            getattr(self._tls, "embedding_phase", None),
        )
        self._tls.sample_id = sample_id
        self._tls.chat_phase = chat_phase
        self._tls.embedding_phase = embedding_phase
        try:
            yield
        finally:
            self._tls.sample_id, self._tls.chat_phase, self._tls.embedding_phase = previous

    def _bucket(self, api_kind: str) -> dict:
        sample = getattr(self._tls, "sample_id", None) or "unscoped"
        phase = getattr(self._tls, "chat_phase" if api_kind == "chat" else "embedding_phase", None) or f"unassigned_{api_kind}"
        sample_usage = self._usage.setdefault(sample, {})
        return sample_usage.setdefault(phase, {
            "calls": 0,
            "prompt_tokens": 0,
            "cached_prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "embedding_calls": 0,
            "embedding_tokens": 0,
            "errors": 0,
            "models": {},
        })

    def _record_chat(self, response: Any) -> None:
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        prompt_details = getattr(usage, "prompt_tokens_details", None)
        completion_details = getattr(usage, "completion_tokens_details", None)
        with self._lock:
            bucket = self._bucket("chat")
            bucket["calls"] += 1
            bucket["prompt_tokens"] += int(getattr(usage, "prompt_tokens", 0) or 0)
            bucket["cached_prompt_tokens"] += int(getattr(prompt_details, "cached_tokens", 0) or 0)
            bucket["completion_tokens"] += int(getattr(usage, "completion_tokens", 0) or 0)
            bucket["reasoning_tokens"] += int(getattr(completion_details, "reasoning_tokens", 0) or 0)
            model = getattr(response, "model", None) or LLM_MODEL
            bucket["models"][model] = bucket["models"].get(model, 0) + 1

    def _record_embedding(self, response: Any) -> None:
        usage = getattr(response, "usage", None)
        with self._lock:
            bucket = self._bucket("embedding")
            bucket["embedding_calls"] += 1
            bucket["embedding_tokens"] += int(getattr(usage, "total_tokens", 0) or 0)
            model = EMBEDDING_MODEL
            bucket["models"][model] = bucket["models"].get(model, 0) + 1

    def _record_error(self, api_kind: str) -> None:
        with self._lock:
            self._bucket(api_kind)["errors"] += 1

    def patch(self) -> None:
        if self._patched:
            return
        import openai

        original_chat = openai.resources.chat.completions.Completions.create
        original_embedding = openai.resources.embeddings.Embeddings.create
        tracker = self

        def chat_create(resource, *args, **kwargs):
            try:
                response = original_chat(resource, *args, **kwargs)
            except Exception:
                tracker._record_error("chat")
                raise
            tracker._record_chat(response)
            return response

        def embedding_create(resource, *args, **kwargs):
            try:
                response = original_embedding(resource, *args, **kwargs)
            except Exception:
                tracker._record_error("embedding")
                raise
            tracker._record_embedding(response)
            return response

        openai.resources.chat.completions.Completions.create = chat_create
        openai.resources.embeddings.Embeddings.create = embedding_create
        self._patched = True

    def snapshot(self) -> dict:
        with self._lock:
            return deepcopy(self._usage)

    def combined(self) -> dict:
        combined: dict[str, dict] = {}
        with self._lock:
            source = deepcopy(self._usage)
        for sample in source.values():
            for phase, usage in sample.items():
                total = combined.setdefault(phase, {
                    "calls": 0,
                    "prompt_tokens": 0,
                    "cached_prompt_tokens": 0,
                    "completion_tokens": 0,
                    "reasoning_tokens": 0,
                    "embedding_calls": 0,
                    "embedding_tokens": 0,
                    "errors": 0,
                    "models": {},
                })
                for key in ("calls", "prompt_tokens", "cached_prompt_tokens", "completion_tokens", "reasoning_tokens", "embedding_calls", "embedding_tokens", "errors"):
                    total[key] += int(usage.get(key, 0))
                for model, count in usage.get("models", {}).items():
                    total["models"][model] = total["models"].get(model, 0) + int(count)
        for phase in combined.values():
            phase["estimated_cost_usd"] = estimated_cost(phase)
        return combined


USAGE = OpenAIUsageTracker()


class _TeeStream:
    def __init__(self, terminal, log_handle):
        self.terminal = terminal
        self.log_handle = log_handle
        self.lock = threading.Lock()

    def write(self, value: str) -> int:
        with self.lock:
            self.terminal.write(value)
            self.log_handle.write(value)
        return len(value)

    def flush(self) -> None:
        with self.lock:
            self.terminal.flush()
            self.log_handle.flush()

    def isatty(self) -> bool:
        return False


def enable_full_log(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a", encoding="utf-8", buffering=1)
    stdout_tee = _TeeStream(sys.__stdout__, handle)
    stderr_tee = _TeeStream(sys.__stderr__, handle)
    sys.stdout = stdout_tee
    sys.stderr = stderr_tee

    def close() -> None:
        stdout_tee.flush()
        stderr_tee.flush()
        sys.stdout = sys.__stdout__
        sys.stderr = sys.__stderr__
        handle.close()

    atexit.register(close)


def save_usage(path: Path) -> dict:
    combined = USAGE.combined()
    payload = {
        "by_sample": USAGE.snapshot(),
        "combined_by_phase": combined,
        "estimated_total_cost_usd": round(sum(item["estimated_cost_usd"] for item in combined.values()), 6),
        "pricing_usd_per_million_tokens": {
            "gpt_4o_mini_input": 0.15,
            "gpt_4o_mini_cached_input": 0.075,
            "gpt_4o_mini_output": 0.60,
            "text_embedding_3_small": 0.02,
        },
    }
    json_write(path, payload)
    return payload


__all__ = [
    "CATEGORIES",
    "EMBEDDING_MODEL",
    "EXPECTED_CATEGORY_COUNTS",
    "EXPECTED_TOTAL",
    "LLM_MODEL",
    "USAGE",
    "WORD_BUDGET",
    "agg",
    "assert_gaama_protocol",
    "enable_full_log",
    "ensure_openai_key",
    "evaluate_ranked",
    "finalize_results",
    "json_write",
    "json_equivalent",
    "jsonl_read",
    "manifest_base",
    "questions",
    "save_usage",
    "sha256",
    "sorted_sessions",
    "trimmed_pack",
    "turn_content",
    "turn_documents",
    "validate_results",
]
