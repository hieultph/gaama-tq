"""
MemoryArena Web Shopping — Mem0 evaluator.
==========================================
Clone of WebShoppingSDKEval with the memory backend swapped to mem0.
Reuses the task's judge (_score_product_selection / attribute coverage),
section parsing, prompt assembly, generation, result-row schema, run(),
and compute_summary.
"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "webshopping"))

import webshopping_eval as ws  # noqa: E402
from gaama.adapters.openai_llm import OpenAILLMAdapter  # noqa: E402
from gaama.config.settings import LLMSettings  # noqa: E402
from mem0_backend import CheckpointedRunMixin, get_thread_memory, mem0_add, mem0_search, wordcap, format_hits  # noqa: E402

_TASK_DIR = Path(ws.__file__).resolve().parent


def _gold_in_hits(ground_truth: dict, hits: List[Dict[str, Any]]) -> bool:
    """Diagnostic: does any GT attribute appear in the retrieved hits?"""
    blob = " ".join((h.get("memory") or "") for h in hits).lower()
    if not blob:
        return False
    return any(str(a).lower() in blob for a in ground_truth.get("attributes", []))


class WebShoppingMem0Eval(CheckpointedRunMixin, ws.WebShoppingSDKEval):

    def _entry_scope(self, entry: dict) -> str:
        # evaluate_entry scopes web-shopping memories by category, not id
        return f"entry_{entry['category']}"
    def __init__(
        self,
        eval_model: str = ws.EVAL_MODEL,
        mem0_llm_model: str = "gpt-4o-mini",
        embed_model: str = "text-embedding-3-small",
        top_k: int = 50,
        infer: bool = True,
        max_memory_words: int = ws.MAX_MEMORY_WORDS,
        max_workers: int = 4,
        output_dir: Path | None = None,
    ):
        super().__init__(
            data_dir=ws.DATA_DIR,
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
        category = entry["category"]
        questions = entry["questions"]
        answers = entry["answers"]
        scope = f"entry_{category}"

        mem = get_thread_memory(self.mem0_root, self.mem0_llm_model, self.embed_model)
        llm = self._llm
        results: List[Dict[str, Any]] = []

        for step_idx in range(len(questions)):
            question = questions[step_idx]
            answer = answers[step_idx]
            global_section = ws._extract_global_section(question)
            local_section = ws._extract_question_body(question)
            title = ws._extract_product_title(question)

            retrieved_text, hits, t_search = "", [], 0.0
            if step_idx == 0:
                prompt = f"{global_section}\n\n{local_section}"
            else:
                hits, t_search = mem0_search(mem, scope, local_section, top_k=self.top_k)
                retrieved_text = wordcap(format_hits(hits), self.max_memory_words)
                if retrieved_text:
                    prompt = (
                        f"{global_section}\n\n"
                        f"## Retrieved Memory\n{retrieved_text}\n\n"
                        f"Question:\n{local_section}"
                    )
                else:
                    prompt = f"{global_section}\n\n{local_section}"

            t0 = time.time()
            hypothesis = (llm.complete(prompt, max_tokens=512, model=self.eval_model, temperature=0) or "").strip()
            t_answer = time.time() - t0

            t0 = time.time()
            scoring = ws._score_product_selection(answer, hypothesis, llm, self.eval_model)
            t_judge = time.time() - t0

            results.append({
                "entry_id": entry["id"],
                "category": category,
                "domain": ws.extract_domain(category),
                "step_idx": step_idx,
                "product_title": title,
                "ground_truth_asin": answer["target_asin"],
                "ground_truth_attributes": answer["attributes"],
                "hypothesis": hypothesis,
                "reward": scoring["reward"],
                "attribute_coverage": scoring["attribute_coverage"],
                "option_match": scoring["option_match"],
                "justification": scoring["justification"],
                "retrieved_memory": retrieved_text,
                "memory_needed": step_idx > 0,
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
            print(f"  {marker} {category} step{step_idx} ({title}): reward={scoring['reward']:.2f}  match={scoring['option_match']}", flush=True)

            attrs_text = ", ".join(answer["attributes"])
            ops, t_add = mem0_add(mem, scope, local_section, f"Selected product Attributes:\n{attrs_text}", infer=self.infer)
            results[-1]["mem0_add_ops"] = ops
            results[-1]["latency_add_s"] = round(t_add, 3)

        del mem
        return results
