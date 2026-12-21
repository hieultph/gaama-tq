# Run plan & cost — GAAMA + Mem0 + HyperMem on LoCoMo-10 with GPT-5.6 Luna

**Goal:** re-run all three memory systems on LoCoMo-10 under GAAMA's identical protocol, swapping the LLM from `gpt-4o-mini` to **GPT-5.6 Luna** for *every* LLM call (construction + answer generation + judge). Only the model changes; retrieval budget, embeddings, dataset, and metric stay fixed.

## Model

GPT-5.6 Luna, OpenAI API (`gpt-5.6-luna`). Pricing (confirmed OpenAI API docs, Aug 2026): **$0.20 / 1M input, $0.02 / 1M cached input, $1.20 / 1M output**. Context 1.05M, max output 128K. Surcharge (2× in / 1.5× out) only above 272K tokens per request — not reached here.

## Protocol (unchanged, GAAMA's)

LoCoMo-10, 1,540 questions (cat 1–4), 1,000-word retrieval budget, `text-embedding-3-small` embeddings (kept — Luna is an LLM, not an embedder), fractional-coverage judge, metric = mean reward ×100. Judge also moves to Luna (per decision), so **reward is not directly comparable** to the existing gpt-4o-mini-judged 79.1 / 66.5 / 63.0 table — this is a fresh, self-consistent Luna run.

## Model-swap edit points

1. `gaama/evals/locomo/config.py:49-50` — `LLM_MODEL` / `EVAL_MODEL` → `gpt-5.6-luna` (GAAMA construction + answer-gen + judge).
2. `gaama/evals/locomo/baselines/eval_mem0_allcats.py:23` — Mem0 `_cfg()` `"model":"gpt-4o-mini"` → `gpt-5.6-luna`.
3. `run_hypermem_locomo.py` + `common/gaama_bridge.py` `answer_and_judge(eval_model=…)` → `gpt-5.6-luna`.

**Prerequisite:** all paths call the model through the OpenAI client. Luna is OpenAI-native, so this is just the model id + existing `OPENAI_API_KEY` — no custom provider adapter needed (unlike a non-OpenAI endpoint).

## Procedure

1. Set model id in the 3 edit points.
2. **Calibration (1 conv, conv-26, per system):** build memory + eval its questions; capture real Luna token/call counts and spot-check 5 retrieved contexts + answers. (~$1.5 total.)
3. Full construction, all 10 convs (cached per conv).
4. Full serving + judging, all 1,540 Q through the shared `gaama_bridge`.
5. Aggregate → per-category mean reward ×100 + micro overall + per-conversation paired t-tests.
6. Order **Mem0 → GAAMA → HyperMem** (cheapest first, so any Luna issue surfaces before the 25.6M-token HyperMem build).

## Measured token volumes (full 10-conv run)

| Component | Mem0 | GAAMA | HyperMem |
|---|---|---|---|
| Construction calls | 190 | 580 | 5,423 |
| Construction in / out | 1.72M / 0.09M | 1.51M / 0.24M | 25.56M / 4.90M |
| Answer-gen in / out (1,540 Q) | 2.29M / 0.09M | 2.29M / 0.09M | 2.29M / 0.09M |
| Judge in / out (1,540 Q) | 0.65M / 0.09M | 0.65M / 0.09M | 0.65M / 0.09M |
| **Total in / out** | **4.66M / 0.27M** | **4.45M / 0.42M** | **28.5M / 5.08M** |

(Construction counts are measured; HyperMem from its own `token_stats/summary.json`. Answer/judge ≈ 1,486/60 and 421/60 tok per Q, ~equal across systems because context is word-capped to 1,000 for all.)

## Cost at Luna pricing ($0.20 in / $1.20 out per 1M)

| System | Input $ | Output $ | **Total** |
|---|---|---|---|
| Mem0 | $0.93 | $0.33 | **$1.26** |
| GAAMA | $0.89 | $0.51 | **$1.40** |
| HyperMem | $5.70 | $6.10 | **$11.80** |
| **All three** | **$7.52** | **$6.94** | **≈ $14.5** |

By phase (all three): construction ≈ **$12.0 (83%)**, answer-gen ≈ $1.7, judge ≈ $0.7. **HyperMem construction alone ≈ $11 (~76% of total).** Embeddings (unchanged) ≈ a few cents.

## Notes / levers

- **Reference:** the same run on gpt-4o-mini is ≈ $9; Luna is 1.33× input / 2× output price.
- **Prompt caching:** cached input is $0.02 (10× off). The answer/judge instruction prefix is stable across 1,540 calls, so automatic caching trims part of the ~$2.4 serving+judge slice; not banked into the estimate.
- **Wall-clock risk is rate limits, not dollars:** 28.8M construction input tokens run mostly through HyperMem; schedule against Luna's TPM limit. HyperMem construction is the long pole.
- Construction *must* be rebuilt for all three (extraction/reflection run on Luna) — this is a full Luna evaluation, not a memory reuse.
