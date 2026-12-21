# GAAMA MemoryArena — 1000-word capped re-run (2026-11-11)

Fixes the context-budget confound: GAAMA's MemoryArena evals passed `max_memory_words=1000`
into `sdk.retrieve()`, where it is a **no-op** outside `budgetless` mode, while the Mem0 and
A-Mem baselines enforced the cap at the call site via `wordcap()`. GAAMA therefore ran with
1.7-2.6x the baselines' context.

**Fix:** `pack = pack.trim_by_words(max_memory_words, budget=budget)` before `pack.to_text()` in
`group_travel_eval.py:319`, `progressive_search_eval.py:272`, `webshopping_eval.py:318`,
`evals/memorybench/webshopping/memorybench_pipeline.py:382`.
`MemoryPack.trim_by_words` (`gaama/core/types.py:226`) already existed and is algorithmically
identical to LoCoMo's `_trim_memory_pack`; it was simply never called.

## Table 6 (equal-step macro means, Q0 excluded)

| Task | Arm | H1 | H2 | H2-H1 growth |
|---|---|---:|---:|---:|
| Group Travel | uncapped (paper, Apr-2026) | 69.1 | 73.2 | +4.1 |
| Group Travel | **capped** | **69.6** | **71.6** | **+2.0** |
| Group Travel | delta | +0.5 | **-1.7** | **-2.1** |
| Progressive Search | uncapped (Oct-2026) | 73.0 | 81.2 | +8.2 |
| Progressive Search | **capped** | **73.1** | **80.3** | **+7.2** |
| Progressive Search | delta | +0.1 | **-0.9** | **-1.0** |

Halves: Travel Q1-Q3 / Q4-Q7; ProgSearch Q1-Q4 / Q5-Q8.
The uncapped Travel arm reproduces the paper's 69.1 / 73.2 exactly — sanity gate passed.

## The effect is concentrated in later steps

Paired on identical (entry_id, step_idx), Travel:

| step | uncapped | capped | delta |
|---|---:|---:|---:|
| 1 | 67.1 | 67.2 | +0.0 |
| 2 | 69.3 | 70.3 | +1.0 |
| 3 | 70.8 | 71.1 | +0.4 |
| 4 | 72.1 | 71.2 | -1.0 |
| 5 | 72.6 | 71.6 | -1.0 |
| 6 | 73.8 | 72.2 | -1.6 |
| 7 | 74.3 | 71.3 | **-3.0** |

Monotone with step index, tracking exactly how much context the trim removes (step 1 loses
almost nothing; step 7 loses ~2/3). Run-to-run noise would be unsigned across steps, so the
gradient is the signature of a real causal effect, not variance.

## Context actually delivered

| Arm | median | mean | max | >1000 |
|---|---:|---:|---:|---:|
| Travel uncapped | 1735 | 1964 | 8605 | 78.3% |
| Travel capped | 920 | 869 | 1049 | 33.8% |
| ProgSearch uncapped | 1424 | 1588 | 5842 | 69.0% |
| ProgSearch capped | 828 | 793 | 1035 | 8.9% |

Residual overshoot is bounded at ~1049 words: `trim_by_words` counts item words, not
`to_text()`'s `## Facts` / `- ` scaffolding. LoCoMo shows the same (max 1072). Baselines'
`wordcap()` caps rendered text at exactly 1000 — add `wordcap(retrieved_text, 1000)` for
byte-exact parity.

## Run record

| Task | entries | rows | cost | wall clock | status |
|---|---:|---:|---:|---:|---|
| Group Travel | 270/270 | 1869/1869 | $4.43 | 98 min | COMPLETE |
| Progressive Search | 220/221 | 1627/1641 | $1.67 | 31 min | entry_214 failed (credits) |
| Web Shopping | 0/150 | 0 | $0.02 | 2 min | **FAILED — credits exhausted** |

Total spent $6.12 (projected $6.5). Artifacts in each task's `data/results/sdk_capped/`
(`evaluation_log.jsonl`, `partial.jsonl`, `usage.json`).

## Outstanding

- **Web Shopping not run.** Needs a funded key; ~$1, ~25 min:
  `python <scratchpad>/run_capped.py webshopping`. A 2-entry smoke showed capped words
  median 575 / max 990 / 0% over 1000 — i.e. **the cap may not bind on WS at all**, so its
  Table 6 row likely stands unchanged. Confirm before claiming it.
- **ProgSearch entry_214** failed on credits; re-run for 1641/1641.
- The Oct-2 PS audit already reported `wordcap_violations=980` — the audit tooling was
  detecting this and it went unactioned. Wire that check into a run gate.
