"""MemoryArena Progressive Search evaluator using paper A-Mem."""
from __future__ import annotations

import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "progressive_search"))

import progressive_search_eval as ps  # noqa: E402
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

_TASK_DIR = Path(ps.__file__).resolve().parent
_STOP = {
    "the", "and", "that", "with", "from", "this", "which", "their", "were", "was",
    "for", "who", "what", "when", "where", "individual", "person", "stated",
}


def _gold_in_hits(gt_clean: str, hits: List[Dict[str, Any]]) -> bool:
    blob = " ".join(str(hit.get("content") or "") for hit in hits).lower()
    if not blob:
        return False
    tokens = [
        token
        for token in "".join(char if char.isalnum() else " " for char in gt_clean.lower()).split()
        if len(token) > 3 and token not in _STOP
    ]
    return any(token in blob for token in tokens)


class ProgressiveSearchAmemEval(AmemCheckpointedRunMixin, ps.ProgressiveSearchSDKEval):
    def __init__(
        self,
        eval_model: str = ps.EVAL_MODEL,
        amem_llm_model: str = "gpt-4o-mini",
        encoder: str = AMEM_DEFAULT_ENCODER,
        k: int = AMEM_DEFAULT_K,
        evo_threshold: int = AMEM_DEFAULT_EVO_THRESHOLD,
        max_memory_words: int = ps.MAX_MEMORY_WORDS,
        memory_enabled: bool = True,
        max_workers: int = 2,
        output_dir: Path | None = None,
    ):
        super().__init__(
            data_dir=ps.DATA_DIR,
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
        num_questions = len(questions)
        memory = get_thread_memory(self.amem_llm_model, self.encoder, self.evo_threshold)
        llm = self._llm
        results: List[Dict[str, Any]] = []
        base_ts = datetime(2025, 1, 1, 12, 0, 0)

        for step_idx in range(num_questions):
            question = questions[step_idx]
            answer = answers[step_idx]
            is_final = step_idx == num_questions - 1

            retrieved_text = ""
            hits: List[Dict[str, Any]] = []
            search_latency = 0.0
            if step_idx == 0 or not self.memory_enabled:
                prompt = question
            else:
                hits, search_latency = amem_search(memory, question, k=self.k)
                retrieved_text = wordcap(format_notes(hits), self.max_memory_words)
                if retrieved_text:
                    prompt = f"## Retrieved Memory\n{retrieved_text}\n\nQuestion:\n{question}"
                else:
                    prompt = question

            t0 = time.time()
            hypothesis = (
                llm.complete(prompt, max_tokens=1024, model=self.eval_model, temperature=0) or ""
            ).strip()
            answer_latency = time.time() - t0

            t0 = time.time()
            scoring = ps._score_answer(answer, hypothesis, llm, self.eval_model)
            judge_latency = time.time() - t0
            gt_clean = ps._strip_citations(answer)

            results.append({
                "entry_id": entry["id"],
                "step_idx": step_idx,
                "num_questions": num_questions,
                "is_final": is_final,
                "question": question,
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
                "gold_in_retrieved": _gold_in_hits(gt_clean, hits),
                "latency_search_s": round(search_latency, 3),
                "latency_answer_s": round(answer_latency, 3),
                "latency_judge_s": round(judge_latency, 3),
            })

            marker = "+" if scoring["reward"] > 0.5 else "~" if scoring["reward"] > 0 else "-"
            tag = " [FINAL]" if is_final else ""
            print(
                f"  {marker} entry_{entry_id} step{step_idx}{tag}: reward={scoring['reward']:.2f}",
                flush=True,
            )

            content = f"{question}\n\nAnswer:\n{gt_clean}"
            timestamp = (base_ts + timedelta(minutes=step_idx)).strftime("%Y%m%d%H%M")
            add_ops, add_latency = amem_add(memory, content, timestamp)
            results[-1]["amem_add_ops"] = add_ops
            results[-1]["latency_add_s"] = round(add_latency, 3)

        return results
