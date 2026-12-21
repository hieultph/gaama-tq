"""Rerun temporal rows that regressed despite unchanged GRAFT retrieval.

This diagnostic separates judge variance from answer-generation variance:

1. Rejudge the exact saved pass-1 and pass-3 answers repeatedly.
2. Regenerate answers repeatedly from the shared, byte-identical retrieval text.

Every model response and reward is retained in a timestamped JSON artifact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from config import (  # noqa: E402
    DATA_PATH,
    EVAL_MODEL,
    MAX_MEMORY_WORDS,
    PPR_BUDGET,
    PPR_EXPANSION_DEPTH,
    PPR_SIM_WEIGHT,
    PPR_WEIGHT,
)
from gaama.config.settings import LLMSettings  # noqa: E402
from gaama.adapters.openai_llm import OpenAILLMAdapter  # noqa: E402
from gaama.core import QueryFilters  # noqa: E402
from gaama.services import answer_from_memory  # noqa: E402
from locomo_eval import (  # noqa: E402
    _compute_hypothesis_reward,
    _trim_memory_pack,
    load_dataset,
)
from run_graft_react import AGENT_ID, DB_NAME, USER_ID, _make_sdk  # noqa: E402


BASE_DIR = _HERE / "data" / "graft_ablation_fixed" / "_base"
WORK_ROOT = _HERE / "data" / "graft_react"
TARGETS = [
    ("conv-26", "When did Caroline join a mentorship program?"),
    ("conv-41", "When did John start boot camp with his family?"),
    ("conv-41", "When did Maria go hiking with her church friends?"),
    ("conv-47", "How long did it take for James to complete his Witcher-inspired game?"),
    ("conv-48", "When did Deborah visit Brazil?"),
]


class _TextPack:
    def __init__(self, text: str) -> None:
        self._text = text

    def to_text(self, include_citations: bool = False) -> str:
        return self._text


class _RetryingLLM:
    def __init__(self, inner: Any, max_retries: int = 40) -> None:
        self._inner = inner
        self._max_retries = max_retries

    def complete(self, prompt: str, **kwargs: Any) -> str:
        delay = 1.0
        for _ in range(self._max_retries):
            try:
                return self._inner.complete(prompt, **kwargs)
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
                time.sleep(min(max(wait, 0.4), 30) + 0.3)
        raise RuntimeError("OpenAI retries exhausted")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _retrieve_text(sdk: Any, question: str, filters: QueryFilters) -> str:
    pack = sdk.retrieve(
        question,
        filters=filters,
        budget=PPR_BUDGET,
        sources="ltm",
        ppr_score_weight=PPR_WEIGHT,
        sim_score_weight=PPR_SIM_WEIGHT,
        semantic_only=False,
        expansion_depth=PPR_EXPANSION_DEPTH,
        max_memory_words=MAX_MEMORY_WORDS,
    )
    pack = _trim_memory_pack(pack, MAX_MEMORY_WORDS, budget=PPR_BUDGET)
    return pack.to_text(include_citations=False).strip()


def _load_saved_row(conv: str, filename: str, question: str) -> dict[str, Any]:
    path = WORK_ROOT / conv / filename
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    matches = [row for row in rows if row.get("question") == question]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {filename} row for {conv}: {question!r}; got {len(matches)}")
    return matches[0]


def _find_gold(dataset: list[dict[str, Any]], conv: str, question: str) -> str:
    sample = next(row for row in dataset if row.get("sample_id") == conv)
    matches = [row for row in sample.get("qa", []) if row.get("question") == question]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one dataset row for {conv}: {question!r}; got {len(matches)}")
    return str(matches[0]["answer"])


def _judge(llm: Any, question: str, gold: str, answer: str) -> dict[str, Any]:
    return _compute_hypothesis_reward(
        question,
        gold,
        answer,
        llm,
        llm_model=EVAL_MODEL,
        temperature=0,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional result path; defaults to a timestamped file under data/graft_react.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Verify targets and retrieval parity without making LLM calls.",
    )
    args = parser.parse_args()
    if args.repeats < 1:
        raise ValueError("--repeats must be positive")

    dataset = load_dataset(DATA_PATH)
    base_sdk = _make_sdk(BASE_DIR)
    llm = None
    if not args.validate_only:
        llm = _RetryingLLM(OpenAILLMAdapter(
            LLMSettings(
                provider="openai",
                model=EVAL_MODEL,
                api_key_env="OPENAI_API_KEY",
                max_tokens=16000,
            )
        ))

    rows: list[dict[str, Any]] = []
    for conv, question in TARGETS:
        filters = QueryFilters(agent_id=AGENT_ID, user_id=USER_ID, task_id=conv)
        edited_sdk = _make_sdk(WORK_ROOT / conv)
        base_memory = _retrieve_text(base_sdk, question, filters)
        graft_memory = _retrieve_text(edited_sdk, question, filters)
        if base_memory != graft_memory:
            raise RuntimeError(f"Retrieval is no longer identical for {conv}: {question}")

        before = _load_saved_row(conv, "pass1_baseline.jsonl", question)
        after = _load_saved_row(conv, "pass3_final.jsonl", question)
        gold = _find_gold(dataset, conv, question)
        row: dict[str, Any] = {
            "conv": conv,
            "question": question,
            "gold": gold,
            "retrieval_equal": True,
            "retrieved_words": len(base_memory.split()),
            "retrieval_sha256": hashlib.sha256(base_memory.encode("utf-8")).hexdigest(),
            "saved_before": {
                "answer": before["hypothesis"],
                "reward": before["reward"],
                "justification": before.get("justification", ""),
            },
            "saved_after": {
                "answer": after["hypothesis"],
                "reward": after["reward"],
                "justification": after.get("justification", ""),
            },
            "rejudgments": {"saved_before": [], "saved_after": []},
            "regenerated": [],
        }

        if not args.validate_only:
            assert llm is not None
            for label, answer in (
                ("saved_before", before["hypothesis"]),
                ("saved_after", after["hypothesis"]),
            ):
                for _ in range(args.repeats):
                    row["rejudgments"][label].append(_judge(llm, question, gold, answer))

            for _ in range(args.repeats):
                answer = answer_from_memory(
                    question,
                    _TextPack(base_memory),
                    llm=llm,
                    model=EVAL_MODEL,
                    temperature=0,
                )
                judged = _judge(llm, question, gold, answer)
                row["regenerated"].append({"answer": answer, **judged})

        rows.append(row)
        print(f"{conv}: retrieval equal, {len(base_memory.split())} words - {question}", flush=True)

    generated_at = datetime.now(timezone.utc).isoformat()
    result = {
        "generated_at": generated_at,
        "model": EVAL_MODEL,
        "temperature": 0,
        "max_memory_words": MAX_MEMORY_WORDS,
        "repeats": args.repeats,
        "validate_only": args.validate_only,
        "targets": rows,
    }
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = args.output or WORK_ROOT / f"temporal_regression_rerun_{stamp}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {output}", flush=True)


if __name__ == "__main__":
    main()
