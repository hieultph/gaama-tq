"""
MemoryArena Progressive Search — Mem0 evaluator.
================================================
Clone of ProgressiveSearchSDKEval with the memory backend swapped to mem0.
Reuses the task's judge (_score_answer), citation stripping, prompt assembly,
generation, result-row schema, run(), and compute_summary.
"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "progressive_search"))

import progressive_search_eval as ps  # noqa: E402
from gaama.adapters.openai_llm import OpenAILLMAdapter  # noqa: E402
from gaama.config.settings import LLMSettings  # noqa: E402
from mem0_backend import CheckpointedRunMixin, get_thread_memory, mem0_add, mem0_search, wordcap, format_hits  # noqa: E402

_TASK_DIR = Path(ps.__file__).resolve().parent

_STOP = {"the", "and", "that", "with", "from", "this", "which", "their", "were", "was",
         "for", "who", "what", "when", "where", "individual", "person", "stated"}


def _gold_in_hits(gt_clean: str, hits: List[Dict[str, Any]]) -> bool:
    """Diagnostic: does any significant token of the reference answer appear in hits?"""
    blob = " ".join((h.get("memory") or "") for h in hits).lower()
    if not blob:
        return False
    toks = [t for t in "".join(c if c.isalnum() else " " for c in gt_clean.lower()).split()
            if len(t) > 3 and t not in _STOP]
    return any(t in blob for t in toks)


class ProgressiveSearchMem0Eval(CheckpointedRunMixin, ps.ProgressiveSearchSDKEval):
    def __init__(
        self,
        eval_model: str = ps.EVAL_MODEL,
        mem0_llm_model: str = "gpt-4o-mini",
        embed_model: str = "text-embedding-3-small",
        top_k: int = 50,
        infer: bool = True,
        max_memory_words: int = ps.MAX_MEMORY_WORDS,
        max_workers: int = 4,
        output_dir: Path | None = None,
    ):
        super().__init__(
            data_dir=ps.DATA_DIR,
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
        num_questions = len(questions)
        scope = f"entry_{entry_id}"

        mem = get_thread_memory(self.mem0_root, self.mem0_llm_model, self.embed_model)
        llm = self._llm
        results: List[Dict[str, Any]] = []

        for step_idx in range(num_questions):
            question = questions[step_idx]
            answer = answers[step_idx]
            is_final = step_idx == num_questions - 1

            retrieved_text, hits, t_search = "", [], 0.0
            if step_idx == 0:
                prompt = question
            else:
                hits, t_search = mem0_search(mem, scope, question, top_k=self.top_k)
                retrieved_text = wordcap(format_hits(hits), self.max_memory_words)
                if retrieved_text:
                    prompt = f"## Retrieved Memory\n{retrieved_text}\n\nQuestion:\n{question}"
                else:
                    prompt = question

            t0 = time.time()
            hypothesis = (llm.complete(prompt, max_tokens=1024, model=self.eval_model, temperature=0) or "").strip()
            t_answer = time.time() - t0

            t0 = time.time()
            scoring = ps._score_answer(answer, hypothesis, llm, self.eval_model)
            t_judge = time.time() - t0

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
                "system": "mem0",
                "infer": self.infer,
                "top_k": self.top_k,
                "mem0_hits": hits,
                "mem0_num_hits": len(hits),
                "retrieved_words": len(retrieved_text.split()),
                "gold_in_retrieved": _gold_in_hits(gt_clean, hits),
                "latency_search_s": round(t_search, 3),
                "latency_answer_s": round(t_answer, 3),
                "latency_judge_s": round(t_judge, 3),
            })

            marker = "+" if scoring["reward"] > 0.5 else "~" if scoring["reward"] > 0 else "-"
            tag = " [FINAL]" if is_final else ""
            print(f"  {marker} entry_{entry_id} step{step_idx}{tag}: reward={scoring['reward']:.2f}", flush=True)

            ops, t_add = mem0_add(mem, scope, question, f"Answer:\n{gt_clean}", infer=self.infer)
            results[-1]["mem0_add_ops"] = ops
            results[-1]["latency_add_s"] = round(t_add, 3)

        del mem
        return results
