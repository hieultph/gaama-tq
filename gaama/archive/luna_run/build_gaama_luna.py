"""Build GAAMA LTM on GPT-5.6 Luna into a FRESH dir. No edits to working pipeline.

Reuses run_create_ltm.create_ltm() verbatim (the real construction pipeline);
luna_compat (imported first) makes every LLM call Luna-valid. Writes to
luna_run/data/ltm_luna/ with its own progress file so it never inherits or
collides with the working gpt-4o-mini build.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_LOCOMO = _HERE.parent                 # gaama/evals/locomo
_REPO = _LOCOMO.parents[2]             # agentic-memory
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_LOCOMO))

import luna_compat as L                 # noqa: E402  (patches OpenAILLMAdapter.complete on import)
import run_create_ltm as rcl            # noqa: E402
from config import SAMPLE_IDS           # noqa: E402

LTM_DIR = _HERE / "data" / "ltm_luna"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-ids", nargs="*", default=None)
    args = ap.parse_args()
    sids = args.sample_ids if args.sample_ids else SAMPLE_IDS

    LTM_DIR.mkdir(parents=True, exist_ok=True)
    # Override the progress file so we DON'T inherit the working build's completed set.
    rcl.PROGRESS_FILE = LTM_DIR / "create_ltm_progress.json"

    print("=" * 70, flush=True)
    print(f"[luna-build-gaama] model={L.LUNA_MODEL} reasoning_effort={L.REASONING_EFFORT}", flush=True)
    print(f"[luna-build-gaama] dir={LTM_DIR}", flush=True)
    print(f"[luna-build-gaama] samples={sids}", flush=True)
    print("=" * 70, flush=True)

    rcl.create_ltm(
        data_dir=LTM_DIR,
        sample_ids=sids,
        llm_model=L.LUNA_MODEL,
    )
    print("[luna-build-gaama] LLM usage:", L.usage_cost_usd(), flush=True)


if __name__ == "__main__":
    main()
