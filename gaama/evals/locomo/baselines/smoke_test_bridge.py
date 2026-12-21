"""Cheap end-to-end validation of the GAAMA-protocol bridge (~2-3 LLM calls).

Feeds a hand-made ranked context to gaama_bridge.eval_question and checks that
generation + the fractional judge run and score sensibly. Does NOT touch any
baseline repo. Cost: a few gpt-4o-mini calls (~$0.001).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import gaama_bridge as gb


def main() -> int:
    # Case 1: the answer IS present in the retrieved context -> expect high reward.
    ctx_hit = [
        "Melanie told Caroline that she adopted a golden retriever puppy named Biscuit in June 2023.",
        "Caroline mentioned she was studying for a counseling certification.",
        "They discussed planning a hiking trip to Yosemite next spring.",
    ]
    r1 = gb.eval_question(
        sample_id="smoke", question_idx=0, category=4, question_type="cat4_detailed",
        question="What is the name of Melanie's dog?", gold="Biscuit", ranked_texts=ctx_hit,
    )
    # Case 2: the answer is NOT present -> expect low reward.
    r2 = gb.eval_question(
        sample_id="smoke", question_idx=1, category=4, question_type="cat4_detailed",
        question="What city does James live in?", gold="Denver", ranked_texts=ctx_hit,
    )

    print("=== Case 1 (answer present) ===")
    print("  hypothesis:", r1["hypothesis"][:160])
    print("  reward:", r1["reward"], "| justification:", r1["justification"][:120])
    print("  retrieved_memory starts with:", repr(r1["retrieved_memory"][:60]))
    print("=== Case 2 (answer absent) ===")
    print("  hypothesis:", r2["hypothesis"][:160])
    print("  reward:", r2["reward"], "| justification:", r2["justification"][:120])

    ok = (
        isinstance(r1["reward"], float) and isinstance(r2["reward"], float)
        and r1["reward"] >= r2["reward"]
        and r1["retrieved_memory"].startswith("## Episodes")
    )
    print("\nSMOKE TEST:", "PASS" if ok else "FAIL",
          f"(reward_hit={r1['reward']} >= reward_miss={r2['reward']}, "
          f"pack_rendered_as_episodes={r1['retrieved_memory'].startswith('## Episodes')})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
