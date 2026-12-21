# Mem0 and A-Mem LoCoMo GAAMA-Parity Plan

Date: 2026-10-04
Status: validated; implementation and execution authorized

## Objective

Run fresh Mem0 and A-Mem evaluations on all 1,540 LoCoMo category 1-4
questions while holding GAAMA's answer-generation and evaluation protocol
constant. Preserve raw rows, full logs, manifests, usage, validation, and a
comparison report.

## Shared Protocol Contract

- Dataset: `gaama/evals/locomo/locomo10.json`
- Conversations: the ten IDs in `gaama/evals/locomo/config.py`
- Questions: Cat1-4 only; expected counts 282/321/96/841 (N=1,540)
- Source unit: one nonempty turn serialized exactly as
  `[session date] speaker: text`; captions excluded from content
- LLM: `gpt-4o-mini`, temperature 0
- Embeddings: `text-embedding-3-small`
- Retrieval payload: hard 1,000-word cap using GAAMA's
  `_trim_memory_pack`; rank preserving
- Answering: exact `gaama/prompts/answer_from_memory.md`, max 512 tokens
- Judge: exact `locomo_eval._compute_hypothesis_reward`, max 400 tokens
- Aggregation: exact micro mean reward used by GAAMA Table 3
- Judge/API failures: never accepted as reward zero; retry and fail the run if
  unresolved

## Mem0 Run

- Package: `mem0ai==2.0.15`
- Construction: GPT-4o-mini, temperature 0
- Store: isolated Chroma collection per conversation
- Ingestion: fresh stores; session order preserved; actual speaker names and
  dates retained in every message
- Search: `Memory.search(..., top_k=50)`; never use the ignored `limit=` kwarg
- Evaluation: ranked memory strings passed unchanged to the shared GAAMA
  bridge, then trimmed to 1,000 payload words

## A-Mem Run

- Paper implementation: `WujiangXu/AgenticMemory`
- Pinned commit: `0c8039f28fdcc08189a23c07a3437d9d2482f9c2`
- Algorithm retained: structured note construction, five-neighbor memory
  evolution/linking, evolved-link expansion, and native query-keyword step
- Paper retrieval depths: Cat1=40, Cat2=40, Cat3=50, Cat4=50
- Shared-control changes required for GAAMA parity: GPT-4o-mini at temperature
  0, `text-embedding-3-small`, identical dated speaker-labelled input, and the
  shared answer/judge/budget bridge
- A-Mem's paper-specific answer prompts and F1/BLEU evaluator are not used;
  they would make the comparison non-equivalent

## Implementation and Validation Sequence

1. Add shared utilities for protocol assertions, source serialization,
   question selection, retry-safe evaluation, usage accounting, manifests,
   result validation, and context statistics.
2. Add a fresh Mem0 parity runner and an A-Mem paper-code adapter/runner.
3. Add unit tests proving speaker/date serialization, top-k configuration,
   category-specific A-Mem k, exact 1,000-word trimming, duplicate detection,
   and judge-failure rejection.
4. Run syntax checks and unit tests.
5. Run one-conversation, one-question smoke tests using fresh temporary stores.
   Validate model snapshot, successful construction/retrieval, payload cap,
   answer/judge success, and artifact schemas.
6. Run all ten conversations for Mem0, then A-Mem. Runs are resumable by
   conversation and never reuse stores from earlier experiments.
7. Independently recompute means from raw JSONL; require exact expected counts,
   unique `(sample_id, question_idx)` keys, rewards in [0,1], no empty answers,
   no judge failures, no payload over 1,000 words, and no logged API errors.
8. Write a final comparison report against GAAMA and the paper rows. Do not
   update the manuscript automatically.

## Expected Cost and Runtime Envelope

- Mem0: roughly $1-2, dominated by construction plus 3,080 answer/judge calls.
- A-Mem: roughly $5-10, dominated by per-turn note construction/evolution,
  1,540 native keyword calls, and 3,080 answer/judge calls.
- These are pre-run envelopes. Final reports use measured API usage.

## Acceptance Rule

A result is reportable only if all 1,540 rows pass the integrity checks. A
partial run, a silently zeroed judge failure, a reused mismatched store, a
wrong source commit, or a context above the payload cap invalidates the run.

