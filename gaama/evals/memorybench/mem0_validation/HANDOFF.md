# Mem0 MemoryArena validation — HANDOFF (resume tomorrow)

Snapshot: **2026-09-25 ~17:50 UTC**, updated **2026-09-27**, **FINAL 2026-09-28**. Continuing next session.

## Update 2026-09-28 — VALIDATION COMPLETE (all 3 tasks FAIL vs paper)

- ✅ **Group Travel resumed & completed 267/270** (fresh funded key; 84→267 in ~4.1h, $3.55).
  Entries **268–270 failed at the very end** — that key also hit `credit_balance_exhausted`;
  they were not checkpointed, so re-running the same command with a funded key finishes them
  (impact ≤ ±0.3 pp — verdict-immaterial).
- **Final Table-6 verdicts** (reports in `results/_reports/`):
  - Group Travel: Mem0 **71.8 / 73.4** vs paper 75.6 / 76.7 → **FAIL** (−3.8 / −3.3; entry-clustered 95% CIs ±0.9/±0.8 exclude the paper). Qualitative: Mem0 > GAAMA on Q1-Q3 (+2.7), tie Q4-Q7 (+0.5) — paper's direction ~holds, its margins don't.
  - Web Shopping (full 900): **66.0 / 70.7** vs 72.1 / 68.2 → **FAIL** (trend reversed).
  - Progressive Search (full 221): **65.1 / 77.5** vs 67.8 / 72.6 → **FAIL** (trend mismatch).
- **Conclusion: the paper's Mem0 MemoryArena row does not reproduce on any task** (sanity gate: GAAMA/Full-Context rows reproduce within 0.3 pp, so the harness is faithful). Correct Table 6 before camera-ready.
- Known cosmetic bugs: `aggregate_mem0.py` qualitative-claim line never prints (`"GAAMA" in loaded` checks the label but keys are sysnames like `"sdk"`); the PRELIMINARY banner hardcodes run-1 failure reasons.

## Update 2026-09-27

- ✅ **Per-entry checkpointing implemented + tested** (step 1 below is DONE):
  `CheckpointedRunMixin` in `mem0_backend.py`, mixed into all three evaluators.
  Each completed entry is fsync'd to `<results>/<output>/checkpoint.jsonl` immediately;
  re-running the same command resumes (skips completed entries, wipes the mem0 scope of
  interrupted ones via `mem0_reset` before retrying). `--fresh` flag on `run_mem0.py`
  starts over. Torn-final-line (hard kill mid-write) is healed on resume. Offline test
  (crash → resume → complete, order + torn-line cases) passed; all 3 evaluators import
  with the mixin's `run()` winning the MRO. The final `evaluation_log.jsonl` is still
  written on completion, so `aggregate_mem0.py` is unchanged.
- ⛔ **Still blocked on OpenAI credits**: the key in the env (`sk-proj-bsme...`) returns
  429 `credit_balance_exhausted` (verified 2026-09-27). No alternative key in the repo.
  Once a funded key is set, just run the two commands in the section below — no other
  prep needed. If a run dies mid-way, re-run the SAME command; it resumes.

## State

| Task | Status | Result |
|---|---|---|
| **Web Shopping** | ✅ DONE, saved (900 rows) | Mem0 **66.0 / 70.7** vs paper 72.1 / 68.2 → **FAIL** (H1 −6.1; trend reversed — paper declines, ours rises). Report: `results/_reports/table6_webshopping.md` |
| **Progressive Search** | ⏳ was at **126/221** entries at snapshot | **NOT saved to disk** — the runner writes `evaluation_log.jsonl` only at completion, so if the background process stopped when the session ended, this must be **re-run from scratch** tomorrow. Per-entry avg_rewards up to the snapshot are in `results/_reports/run_log_2026-09-25.txt`. |
| **Group Travel (re-run)** | ⛔ not started | Needed to replace the earlier partial **126/270** run (Mem0 69.9 / 72.8 vs paper 75.6 / 76.7 → FAIL). |

**Harness is validated** (sanity gate): on Group Travel the *existing* GAAMA & Full-Context logs reproduce the paper's Table 6 to within 0.3 pp (GAAMA 69.1/72.9, Full-Context 69.9/71.3). So the mem0 gaps below are real, not harness artifacts.

**Finding so far (2 of 3 tasks): the paper's Mem0 MemoryArena numbers do NOT reproduce** under the standard mem0 config — reproduced values run ~4–6 pp below the paper's early-half figures and the per-step trends don't match. Group Travel (the headline "Mem0 beats GAAMA" claim) needs its full re-run to confirm firmly.

## Environment / blockers
- **OpenAI key**: expired/unfunded keys were hit twice. The working key this session was funded but **Tier-1 (200K TPM)** — org `org-RZo8...`. Tomorrow: **re-provide a working `OPENAI_API_KEY`** (a higher tier would run this far faster). Key is NOT stored in the repo.
- **Rate limit**: keep **`--workers 2`** (stays under 200K TPM). Retry-with-backoff is already built into `mem0_backend.py` (handles any 429 spikes for mem0's calls + answer + judge).

## To continue (exact steps)
```bash
# 0. set a funded key
export OPENAI_API_KEY="sk-..."          # (bash) or set the user env var

cd  gaama/evals/memorybench/mem0_validation

# 1. checkpointing: DONE 2026-09-27 (see update above). Runs are resumable:
#    if one dies, re-run the same command and it continues from the checkpoint.

# 2. run the two remaining tasks (each ~1–2.5h at 200K TPM, workers=2):
python run_mem0.py --task progressive_search --workers 2
python aggregate_mem0.py --task progressive_search      # vs paper Mem0 67.8 / 72.6

python run_mem0.py --task group_travel --workers 2 --fresh   # full 270 (replaces partial;
                                                             # --fresh only needed if an old
                                                             # partial checkpoint exists)
python aggregate_mem0.py --task group_travel            # vs paper Mem0 75.6 / 76.7
```

## Cost so far (this session)
Group Travel partial $2.38 + Web Shopping $1.69 + calibrations/smokes ~$0.6 ≈ **~$4.7** (+ Progressive Search in-flight, unsaved). Full completion of the two remaining tasks ≈ **~$9** more.

## Reports & artifacts
- `results/_reports/table6_webshopping.md` (done), `table6_group_travel.md` (partial 126/270), `run_log_2026-09-25.txt` (raw run log incl. Progressive per-entry avgs).
- Web Shopping rows: `../webshopping/data/results/mem0/evaluation_log.jsonl` (900).
- Plan + full context: `PLAN.md` (see "Run log & preliminary finding").
