"""Run HyperMem retrieval + GAAMA Luna-bridge scoring for given samples.

Consumes an already-built HyperMem experiment (stages 1-3) and scores each
question through GAAMA's answerer + fractional judge on GPT-5.6 Luna, writing
results/hypermem/conv-*_luna.jsonl (same schema as gaama/mem0).
"""
from __future__ import annotations

import os
rgparse
import importlib.util
import sys
from pathlib import Path

LUNA_RUN = Path(__file__).resolve().parent
LOCOMO = LUNA_RUN.parent
BASELINES = LOCOMO / "baselines"
REPO = LOCOMO.parents[2]
for p in (str(REPO), str(LOCOMO), str(BASELINES), str(LUNA_RUN)):
    if p not in sys.path:
        sys.path.insert(0, p)

import luna_compat as L                     # patches OpenAILLMAdapter.complete for Luna
from common import gaama_bridge as gb        # noqa: E402
gb.EVAL_MODEL = L.LUNA_MODEL                  # route bridge answer+judge to Luna

HM_REPO = Path(os.environ.get("HYPERMEM_REPO", "./third_party/HyperMem"))
OUT = LUNA_RUN / "results" / "hypermem"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-name", required=True)
    ap.add_argument("--samples", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location("rhl", str(BASELINES / "run_hypermem_locomo.py"))
    rhl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rhl)

    argv = ["run", "--repo-path", str(HM_REPO), "--exp-name", args.exp_name,
            "--out-dir", str(OUT), "--workers", str(args.workers)]
    if args.samples:
        argv += ["--samples", *args.samples]
    sys.argv = argv
    rhl.main()
    print("[hypermem-luna] answer+judge usage:", L.usage_cost_usd(), flush=True)


if __name__ == "__main__":
    main()
