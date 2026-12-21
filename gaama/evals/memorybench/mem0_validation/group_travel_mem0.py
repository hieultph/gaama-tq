"""
MemoryArena Group Travel Planner — Mem0 evaluator.
==================================================
GroupTravelMem0Eval is a line-for-line clone of GroupTravelSDKEval that swaps
ONLY the memory backend (GAAMA SDK -> mem0). It reuses the task's judge
(_score_itinerary), formatters, prompt assembly, generation call, result-row
schema, run() orchestration, and compute_summary — so mem0-vs-GAAMA differ in
nothing but retrieval. Extra mem0 trace fields are added per row (§6 of PLAN.md).
"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))                      # for mem0_backend
sys.path.insert(0, str(_HERE.parent / "group_travel"))  # for group_travel_eval + its config

import group_travel_eval as gt  # noqa: E402  (imports gaama.api + group_travel/config)
from gaama.adapters.openai_llm import OpenAILLMAdapter  # noqa: E402
from gaama.config.settings import LLMSettings  # noqa: E402
from mem0_backend import CheckpointedRunMixin, get_thread_memory, mem0_add, mem0_search, wordcap, format_hits  # noqa: E402

_TASK_DIR = Path(gt.__file__).resolve().parent


def _gold_in_hits(ground_truth: List[dict], hits: List[Dict[str, Any]]) -> bool:
    """Diagnostic: does any GT itinerary field-value appear in the retrieved hits?"""
    blob = " ".join((h.get("memory") or "") for h in hits).lower()
    if not blob:
        return False
    for day in ground_truth:
        for field in gt._PLAN_FIELDS:
            val = str(day.get(field, "-")).strip().lower()
            if val and val != "-" and val in blob:
                return True
    return False


class GroupTravelMem0Eval(CheckpointedRunMixin, gt.GroupTravelSDKEval):
    def __init__(
        self,
        eval_model: str = gt.EVAL_MODEL,
        mem0_llm_model: str = "gpt-4o-mini",
        embed_model: str = "text-embedding-3-small",
        top_k: int = 50,
        infer: bool = True,
        max_memory_words: int = gt.MAX_MEMORY_WORDS,
        max_workers: int = 4,
        output_dir: Path | None = None,
    ):
        super().__init__(
            data_dir=gt.DATA_DIR,
            eval_model=eval_model,
            max_memory_words=max_memory_words,
            max_workers=max_workers,
            output_dir=output_dir or (_TASK_DIR / "data" / "results" / "mem0"),
        )
        self.mem0_root = _TASK_DIR / "data" / "mem0_stores"
        self.mem0_llm_model = mem0_llm_model
        self.embed_model = embed_model
        self.top_k = top_k
        self.infer = infer
        self._llm = OpenAILLMAdapter(LLMSettings(
            provider="openai", model=eval_model, api_key_env="OPENAI_API_KEY", max_tokens=16000,
        ))

    def cleanup(self):
        if self.mem0_root.exists():
            shutil.rmtree(self.mem0_root, ignore_errors=True)
            print(f"Cleaned mem0 stores in {self.mem0_root}", flush=True)
        if self.output_dir.exists():
            for f in self.output_dir.glob("*"):
                if f.is_file():
                    f.unlink()
            print(f"Cleaned {self.output_dir}", flush=True)

    def evaluate_entry(self, entry: dict) -> List[Dict[str, Any]]:
        entry_id = str(entry["id"])
        questions = entry["questions"]
        answers = entry["answers"]
        base_context = gt._format_base_context(entry)
        scope = f"entry_{entry_id}"

        mem = get_thread_memory(self.mem0_root, self.mem0_llm_model, self.embed_model)
        llm = self._llm
        results: List[Dict[str, Any]] = []

        for step_idx in range(len(questions)):
            question = questions[step_idx]
            answer = answers[step_idx]
            person_name = gt._extract_person_name(question)

            retrieved_text, hits, t_search = "", [], 0.0
            if step_idx == 0:
                prompt = f"{base_context}\n\n{question}"
            else:
                hits, t_search = mem0_search(mem, scope, question, top_k=self.top_k)
                retrieved_text = wordcap(format_hits(hits), self.max_memory_words)
                if retrieved_text:
                    prompt = (
                        f"{base_context}\n\n"
                        f"## Retrieved Memory\n{retrieved_text}\n\n"
                        f"Question:\n{question}"
                    )
                else:
                    prompt = f"{base_context}\n\n{question}"

            t0 = time.time()
            hypothesis = (llm.complete(prompt, max_tokens=1024, model=self.eval_model, temperature=0) or "").strip()
            t_answer = time.time() - t0

            t0 = time.time()
            scoring = gt._score_itinerary(answer, hypothesis, llm, self.eval_model)
            t_judge = time.time() - t0

            results.append({
                # --- base fields (identical to GroupTravelSDKEval) ---
                "entry_id": entry["id"],
                "step_idx": step_idx,
                "person_name": person_name,
                "ground_truth": answer,
                "hypothesis": hypothesis,
                "reward": scoring["reward"],
                "justification": scoring["justification"],
                "retrieved_memory": retrieved_text,
                "memory_needed": step_idx > 0,
                # --- mem0 trace block ---
                "system": "mem0",
                "infer": self.infer,
                "top_k": self.top_k,
                "mem0_hits": hits,
                "mem0_num_hits": len(hits),
                "retrieved_words": len(retrieved_text.split()),
                "gold_in_retrieved": _gold_in_hits(answer, hits),
                "latency_search_s": round(t_search, 3),
                "latency_answer_s": round(t_answer, 3),
                "latency_judge_s": round(t_judge, 3),
            })

            marker = "+" if scoring["reward"] > 0.5 else "~" if scoring["reward"] > 0 else "-"
            print(f"  {marker} entry_{entry_id} step{step_idx} ({person_name}): reward={scoring['reward']:.2f}", flush=True)

            # --- Ingest GT itinerary into mem0 (every step, mirroring the SDK harness) ---
            answer_text = gt._format_daily_plans(answer)
            ops, t_add = mem0_add(mem, scope, question, f"Planned itinerary:\n{answer_text}", infer=self.infer)
            results[-1]["mem0_add_ops"] = ops
            results[-1]["latency_add_s"] = round(t_add, 3)

        del mem
        return results
