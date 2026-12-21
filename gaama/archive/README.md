# Archive

Superseded code, kept for provenance. **Nothing here is a supported entry
point**, and these files are not maintained against the current package — some
import symbols that the cleanup removed (the four-category `RetrievalBudget`,
`GRAFTEditOp`/`GRAFTReport`, `GraphRepairer`). To run them, check out a commit
from before the cleanup.

## `graft_pipeline_v1/`

The original GRAFT: a fixed six-phase pipeline (decompose → explore → reason
and plan → verify → targeted fact extraction → edit) plus the later "self-flag"
variant that folded sufficiency triage into the answer call.

Both were **superseded by the bounded-ReAct design** now in
`gaama/services/graph_repair_agent.py`, which is what the paper describes in
Section 3.5. The self-flag design was dropped because it cost roughly a point
of answer accuracy; the pipeline was dropped in favour of multi-angle
investigation plus answer memoization.

| File | What it was |
|---|---|
| `graph_repairer.py` | The six-phase pipeline repairer |
| `run_graft.py` | LoCoMo runner for the pipeline |
| `run_graft_selfflag.py` | LoCoMo runner for the self-flag variant |
| `prompts/graft_decompose*.md` | Sub-question decomposition |
| `prompts/graft_reason_and_plan*.md` | Edit planning |
| `prompts/graft_verify.md`, `prompts/graft_judge.md` | Pre-insert verification |
| `prompts/graft_targeted_fact_extraction.md` | Targeted extraction |
| `prompts/graft_triage_min.md` | Minimal triage prompt (unreferenced) |

The surviving self-flag answering policy is still reachable in the live package
as `services.answer_from_memory.answer_with_sufficiency` + the
`answer_from_memory_flagged` prompt, retained so that ablation can be
reproduced. The paper's pipeline uses `triage_sufficiency` instead.

## `locomo_scripts/`

One-off investigation scripts from the development sessions — prompt-effect
isolation, retrieval toggles, stored-vs-live retrieval diffs, temporal
regression reruns, category-specific re-answers, run summarizers. They answered
a question once and were not generalized.

The reproduction entry points that replaced them live in `gaama/evals/locomo/`
and are listed in the repository README.
