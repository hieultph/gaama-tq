"""MemoryArena Group Travel Planner evaluator using paper A-Mem."""
from __future__ import annotations

import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List

import sys

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "group_travel"))

import group_travel_eval as gt  # noqa: E402
from gaama.adapters.openai_llm import OpenAILLMAdapter  # noqa: E402
from gaama.config.settings import LLMSettings  # noqa: E402
from amem_backend import (  # noqa: E402
    AMEM_DEFAULT_ENCODER,
    AMEM_DEFAULT_EVO_THRESHOLD,
    AMEM_DEFAULT_K,
    AmemCheckpointedRunMixin,
    amem_add,
    amem_search,
    format_notes,
    get_thread_memory,
    wordcap,
)

_TASK_DIR = Path(gt.__file__).resolve().parent


def _gold_in_hits(ground_truth: List[dict], hits: List[Dict[str, Any]]) -> bool:
    blob = " ".join(str(hit.get("content") or "") for hit in hits).lower()
    if not blob:
        return False
    for day in ground_truth:
        for field in gt._PLAN_FIELDS:
            value = str(day.get(field, "-")).strip().lower()
            if value and value != "-" and value in blob:
                return True
    return False


class GroupTravelAmemEval(AmemCheckpointedRunMixin, gt.GroupTravelSDKEval):
    def __init__(
        self,
        eval_model: str = gt.EVAL_MODEL,
        amem_llm_model: str = "gpt-4o-mini",
        encoder: str = AMEM_DEFAULT_ENCODER,
        k: int = AMEM_DEFAULT_K,
        evo_threshold: int = AMEM_DEFAULT_EVO_THRESHOLD,
        max_memory_words: int = gt.MAX_MEMORY_WORDS,
        memory_enabled: bool = True,
        max_workers: int = 2,
        output_dir: Path | None = None,
    ):
        super().__init__(
            data_dir=gt.DATA_DIR,
            eval_model=eval_model,
            max_memory_words=max_memory_words,
            max_workers=max_workers,
            output_dir=output_dir or (_TASK_DIR / "data" / "results" / "amem"),
        )
        self.amem_llm_model = amem_llm_model
        self.encoder = encoder
        self.k = k
        self.evo_threshold = evo_threshold
        self.memory_enabled = memory_enabled
        self.config_name = "stock"
        self._llm = OpenAILLMAdapter(LLMSettings(
            provider="openai",
            model=eval_model,
            api_key_env="OPENAI_API_KEY",
            max_tokens=16000,
        ))

    def cleanup(self) -> None:
        if self.output_dir.exists():
            for path in self.output_dir.glob("*"):
                if path.is_file():
                    path.unlink()
            print(f"Cleaned {self.output_dir}", flush=True)

    def evaluate_entry(self, entry: dict) -> List[Dict[str, Any]]:
        entry_id = str(entry["id"])
        questions = entry["questions"]
        answers = entry["answers"]
        base_context = gt._format_base_context(entry)
        memory = get_thread_memory(self.amem_llm_model, self.encoder, self.evo_threshold)
        llm = self._llm
        results: List[Dict[str, Any]] = []
        base_ts = datetime(2025, 1, 1, 12, 0, 0)

        for step_idx in range(len(questions)):
            question = questions[step_idx]
            answer = answers[step_idx]
            person_name = gt._extract_person_name(question)

            retrieved_text = ""
            hits: List[Dict[str, Any]] = []
            search_latency = 0.0
            if step_idx == 0 or not self.memory_enabled:
                prompt = f"{base_context}\n\n{question}"
            else:
                hits, search_latency = amem_search(memory, question, k=self.k)
                retrieved_text = wordcap(format_notes(hits), self.max_memory_words)
                if retrieved_text:
                    prompt = (
                        f"{base_context}\n\n"
                        f"## Retrieved Memory\n{retrieved_text}\n\n"
                        f"Question:\n{question}"
                    )
                else:
                    prompt = f"{base_context}\n\n{question}"

            t0 = time.time()
            hypothesis = (
                llm.complete(prompt, max_tokens=1024, model=self.eval_model, temperature=0) or ""
            ).strip()
            answer_latency = time.time() - t0

            t0 = time.time()
            scoring = gt._score_itinerary(answer, hypothesis, llm, self.eval_model)
            judge_latency = time.time() - t0

            results.append({
                "entry_id": entry["id"],
                "step_idx": step_idx,
                "person_name": person_name,
                "ground_truth": answer,
                "hypothesis": hypothesis,
                "reward": scoring["reward"],
                "justification": scoring["justification"],
                "retrieved_memory": retrieved_text,
                "memory_needed": step_idx > 0,
                "system": "amem",
                "config": self.config_name,
                "memory_enabled": self.memory_enabled,
                "k": self.k,
                "evo_threshold": self.evo_threshold,
                "encoder": self.encoder,
                "amem_hits": hits,
                "amem_num_hits": len(hits),
                "retrieved_words": len(retrieved_text.split()),
                "gold_in_retrieved": _gold_in_hits(answer, hits),
                "latency_search_s": round(search_latency, 3),
                "latency_answer_s": round(answer_latency, 3),
                "latency_judge_s": round(judge_latency, 3),
            })

            marker = "+" if scoring["reward"] > 0.5 else "~" if scoring["reward"] > 0 else "-"
            print(
                f"  {marker} entry_{entry_id} step{step_idx} ({person_name}): "
                f"reward={scoring['reward']:.2f}",
                flush=True,
            )

            answer_text = gt._format_daily_plans(answer)
            content = f"{question}\n\nPlanned itinerary:\n{answer_text}"
            timestamp = (base_ts + timedelta(minutes=step_idx)).strftime("%Y%m%d%H%M")
            add_ops, add_latency = amem_add(memory, content, timestamp)
            results[-1]["amem_add_ops"] = add_ops
            results[-1]["latency_add_s"] = round(add_latency, 3)

        return results
