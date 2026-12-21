"""Evaluate GAAMA (PPR retrieval) on GPT-5.6 Luna. No edits to working pipeline.

Reuses locomo_eval.evaluate_sample() verbatim -> retrieval (PPR, LLM-free),
1000-word trim, answer_from_memory, fractional-coverage judge, compute_summary.
luna_compat routes answer+judge through the Luna-valid path. Only variables
changed vs the paper run: the LTM was built on Luna and eval_model=Luna.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_LOCOMO = _HERE.parent
_REPO = _LOCOMO.parents[2]
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_LOCOMO))

import luna_compat as L                                     # noqa: E402
from gaama.api import create_default_sdk                    # noqa: E402
from gaama.config.settings import (                          # noqa: E402
    SDKSettings, StorageSettings, LLMSettings, EmbeddingSettings,
)
from config import (                                         # noqa: E402
    SAMPLE_IDS, PPR_BUDGET, PPR_WEIGHT, PPR_SIM_WEIGHT, PPR_EXPANSION_DEPTH,
    MAX_MEMORY_WORDS, EMBEDDING_MODEL, MAX_WORKERS, CATEGORY_NAMES,
)
from locomo_eval import evaluate_sample, compute_summary, save_results_jsonl  # noqa: E402

AGENT_ID = "agent-locomo"
LTM_DIR = _HERE / "data" / "ltm_luna"
OUT = _HERE / "results" / "gaama"
DATA_PATH = _LOCOMO / "locomo10.json"
DB_NAME = "locomo_memory.sqlite"


def _make_sdk():
    settings = SDKSettings(
        storage=StorageSettings(sqlite_path=LTM_DIR / DB_NAME, blob_root=LTM_DIR / "blobs"),
        llm=LLMSettings(provider="openai", model=L.LUNA_MODEL, api_key_env="OPENAI_API_KEY", max_tokens=16000),
        embedding=EmbeddingSettings(model=EMBEDDING_MODEL, api_key_env="OPENAI_API_KEY"),
    )
    return create_default_sdk(settings, agent_id=AGENT_ID)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-ids", nargs="*", default=None)
    ap.add_argument("--max-workers", type=int, default=MAX_WORKERS)
    args = ap.parse_args()
    sids = args.sample_ids if args.sample_ids else SAMPLE_IDS
    workers = args.max_workers

    OUT.mkdir(parents=True, exist_ok=True)
    print("=" * 70, flush=True)
    print(f"[luna-eval-gaama] model={L.LUNA_MODEL} reasoning={L.REASONING_EFFORT} samples={sids}", flush=True)
    print("=" * 70, flush=True)

    sdk = _make_sdk()
    t0 = time.time()
    allr = []
    for sid in sids:
        try:
            res = evaluate_sample(
                sdk=sdk, data_path=DATA_PATH, sample_id=sid,
                categories=list(CATEGORY_NAMES.keys()), budget=PPR_BUDGET,
                max_memory_words=MAX_MEMORY_WORDS, ppr_weight=PPR_WEIGHT,
                sim_weight=PPR_SIM_WEIGHT, semantic_only=False,
                expansion_depth=PPR_EXPANSION_DEPTH, eval_model=L.LUNA_MODEL,
                max_workers=MAX_WORKERS,
            )
            res = [r for r in res if r.get("sample_id") == sid]
            save_results_jsonl(res, OUT / f"{sid}_luna.jsonl")
            allr.extend(res)
            print(f"[{sid}] {len(res)} questions done", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[{sid}] ERROR: {type(e).__name__}: {e}", flush=True)

    summary = compute_summary(allr)
    (OUT / "summary_luna.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT / "usage_luna.json").write_text(json.dumps(L.usage_cost_usd(), indent=2), encoding="utf-8")
    print(f"\n[luna-eval-gaama] answer+judge usage: {L.usage_cost_usd()}", flush=True)
    print(f"[luna-eval-gaama] done in {time.time()-t0:.0f}s  overall={summary.get('overall')}  N={summary.get('total')}", flush=True)


if __name__ == "__main__":
    main()
