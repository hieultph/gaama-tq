# Plan — Validate the paper's **A-Mem** results on MemoryArena (MemoryBench)

Status: **DRAFT — not started.** Companion to `../mem0_validation/PLAN.md`, which this deliberately mirrors (same harness, same swap-only-the-backend principle, same acceptance rule) so the two baseline validations are directly comparable.

---

## 1. Why this exists (the gap we are closing)

A-Mem (Xu et al., 2025) is a baseline in Table 6 of the GAAMA paper on all three MemoryArena tasks. Unlike the Mem0 row — which had **no artifact at all** — the A-Mem row **does** have archived evidence, and it reproduces the table exactly:

| Archived file | Reproduces |
|---|---|
| `group_travel/amem_results.txt` | Travel Q1–Q3 = 71.9, Q4–Q7 = 75.5 ✓ |
| `webshopping/amem_results.txt` | WS Q1–Q2 = 63.9, Q3–Q5 = 45.2 ✓ |
| `progressive_search/amem_results.txt` | PS Q1–Q4 = 73.2, Q5–Q8 = 82.0 ✓ |

So the *transcription* into Table 6 is verified (`review_response/verification_notes.md:49–53`). What is **not** established is everything upstream of those three files:

1. **No runner.** A repo-wide search finds no A-Mem harness for MemoryArena — or for any benchmark. Nothing in the tree prints the `REWARD SUMMARY — <task> (A-Mem)` / `Step 0 (no memory)` format of those files, so they were produced by a script that is not archived here. (Every `agentic_memory` import in the tree is our **own** SDK at `sdk/agentic_memory`, not A-Mem's package of the same name — see §4.1.)
2. **No raw rows.** Only aggregate per-step means survive: no per-entry rewards, no hypotheses, no retrieved memory, no judge justifications. Nothing can be re-scored, re-aggregated, or error-analysed.
3. **No config or version manifest.** A-Mem's embedding model, `k`, `evo_threshold`, LLM, and library revision are all unknown.
4. **No protocol-parity evidence.** Whether the run used this harness's judge, prompt assembly, 1 000-word budget, per-entry isolation, and ingest schedule is unrecorded — and for Web Shopping a materially different older pipeline exists in the tree (§9, risk 3).

**The stakes went up in the current revision.** After the Mem0 row was corrected (`gaama_paper_revised.tex`), **A-Mem is now the bolded best system on two of three tasks** — Travel (71.9/75.5) and Progressive Search (73.2/82.0). And its Web Shopping collapse is the load-bearing evidence for the abstract's claim that *"every competitor degrades in at least one category"*: A-Mem scores **0.80 at step 0 with no memory at all**, then **0.42–0.43 by steps 4–5 with memory**. A baseline that is *hurt* by its own memory is a strong claim to publish on an unreproducible run.

**Objective.** Re-derive A-Mem's three MemoryArena rows under this harness's exact protocol, with archived per-step logs, so each cell is either **CONFIRMED** or **CORRECTED** — and, specifically, determine whether the Web Shopping collapse is a property of A-Mem or an artefact of the unrecorded run.

---

## 2. Validation targets

Reward = fraction of reference key-info present in the hypothesis, ×100. Q0 excluded from the halves. Halves per the Table 6 caption: Travel Q1–Q3 / Q4–Q7; Web Shopping Q1–Q2 / Q3–Q5; Progressive Search Q1–Q4 / Q5–Q8.

| Task | Archived **A-Mem** (H1/H2) | GAAMA | Full-Context | Claim to check |
|---|---|---|---|---|
| **Web Shopping** (P0) | **63.9 / 45.2** | 72.5 / 72.4 | 68.1 / 69.8 | A-Mem *degrades sharply* H1→H2 (−18.7 pp) and ends **27.2 pp** below GAAMA; memory scores **worse than no memory** (step 0 = 80.1) |
| **Group Travel** (P1) | **71.9 / 75.5** | 69.1 / 73.2 | 69.9 / 71.5 | A-Mem is **#1 on the task** (bolded), above GAAMA and Full-Context in both halves; monotone rise Q1→Q7 |
| **Progressive Search** (P2) | **73.2 / 82.0** | 72.7 / 81.4 | 71.7 / 81.3 | A-Mem is **#1 on the task** (bolded), marginally above GAAMA in both halves |

Full archived per-step series to reproduce is in **Appendix B** — including the step counts (270/233/186/100 for Travel, etc.), which are themselves a parity check: a faithful re-run must produce the same `n` per step.

**Decision rule (same as the Mem0 validation).** A cell is **VALIDATED** iff the reproduced half lands within **±2.0 pp** of the archived value *and* the qualitative claim holds. Otherwise **DISCREPANCY**, and the reproduced value is reported as the correction. ±2.0 pp is our standing estimate of judge + run-to-run noise; §8.4 hardens it with a repeat on the decisive task.

---

## 3. Scope, priority, data

| Task | Dataset | Entries / Qs | Priority | GAAMA + FC logs on disk? |
|---|---|---|---|---|
| Web Shopping | `evals/memorybench/webshopping/data.jsonl` (top level — the gaama-tree copy is absent) | 150 / 900 | **P0** | ❌ none (mem0 only) |
| Group Travel | `group_travel/data/group_travel_planner.jsonl` | 270 / 1 869 | **P1** | ✅ `data/results/{sdk,baseline}/evaluation_log.jsonl`, 1 869 rows each |
| Progressive Search | `progressive_search/data/progressive_search.jsonl` | 221 / 1 641 | **P2** | ❌ none (mem0 only) |

**Why Web Shopping is P0** (a deliberate departure from the Mem0 plan's ordering): it is the **cheapest** task (900 steps), it carries the **most surprising** claim, and it is the only task where the archived numbers say memory *hurts* — the single result most likely to be an artefact and most damaging if it is. Travel follows because it is the only task with local GAAMA/Full-Context logs, so A-Mem's "#1" claim can be re-checked against re-aggregated comparators rather than against Table 6 alone.

---

## 4. Design principle — swap **only** the memory backend

Identical to the Mem0 validation: each task's `*SDKEval` differs from every other system in exactly two places — how memory is written and how it is read. Subclass the task evaluator, override `cleanup()` and `evaluate_entry()`, and **import** its judge, formatters, prompt assembly, generation call, row schema, and `compute_summary` verbatim.

```
WRITE  (after scoring step k)   sdk.ingest(TraceEvent(...)) + sdk.create(...)   ->  amem.add_note(content, time=...)
READ   (steps k>=1)             sdk.retrieve(...).to_text()                     ->  amem.search_agentic(question, k)  -> format -> wordcap(1000)
```

Everything else — dataset, sequential per-step protocol, `base_context`, `llm.complete(prompt, max_tokens=…, temperature=0)`, and the judge — is shared code, so any difference in score is attributable to memory.

### 4.1 ⚠️ Namespace collision — read this before installing anything

**A-Mem's Python package is named `agentic_memory` — exactly the name of our own SDK package at `sdk/agentic_memory`.** `pytest.ini` puts `sdk` on `pythonpath`, and several eval scripts insert it into `sys.path`. If both are importable, `import agentic_memory` silently resolves to **ours** and the "A-Mem" run would in fact be a GAAMA run that appears to work. This is the highest-severity trap in this plan.

Mitigations, all three required:
1. **Vendor, don't pip-install into the shared env.** Clone `agiresearch/A-mem` to `third_party/amem/` (repo-relative, git-ignored) and import it through an explicit loader in `amem_backend.py` that prepends *only* that path.
2. **Never put `sdk/` on `sys.path` in this validation.** The MemoryArena harness imports `gaama.*`, not `agentic_memory.*`, so nothing here needs it. Do not run these scripts through `pytest`.
3. **Assert at import time and record it**: `assert Path(agentic_memory.__file__).resolve().is_relative_to(AMEM_ROOT)`, and write the resolved path plus `git rev-parse HEAD` of the clone into `MANIFEST.md`. A smoke test (§8.3 step 0) must fail loudly if the wrong package wins.

### 4.2 A-Mem configuration — the primary unknown

A-Mem is not installed (`agentic_memory` → not found) and its config for the archived runs is unrecorded. Its dependencies mostly are present (`chromadb`, `sentence_transformers`, `openai`, `nltk`, `rank_bm25` all import in the current env).

Pin at implementation time from the clone; the expected surface is a memory system constructed with an encoder model, an LLM backend/model, and an evolution threshold, exposing `add_note(content, time=…)` and `search_agentic(query, k)`. **Verify the exact signatures and return shape against the cloned source before writing the runners** — do not code against the signatures assumed here.

Two defensible configurations, and the plan runs both:

| | **A. Stock (primary)** | **B. Embedding-parity (ablation)** |
|---|---|---|
| Encoder | A-Mem default (`all-MiniLM-L6-v2`, local) | `text-embedding-3-small` |
| LLM | `gpt-4o-mini`, temp 0 | same |
| `k` | A-Mem default | same |
| `evo_threshold` | A-Mem default | same |
| Rationale | A-Mem "as the authors ship it" — the honest baseline for a comparison table | matches GAAMA and the Mem0 validation, isolating encoder effects |

**A is primary** because a baseline row should represent the system as published, and because the archived run most plausibly used defaults. **B runs on P0 only** (~$2) and bounds how much of any gap is attributable to the encoder rather than to A-Mem. Record the choice in `MANIFEST.md` as an explicit assumption — intrinsic to validating a run that left no config behind.

### 4.3 Determinism, isolation, concurrency

- **Per-entry isolation is real and must be preserved.** Travel/PS scope by entry id; Web Shopping scopes by `category`, which is **unique per entry** (verified: 150 categories for 150 entries), so it is per-entry isolation too — matching the paper's protocol claim. One A-Mem store per entry, wiped before the entry runs.
- **A-Mem is order-dependent in a way mem0 is not.** `add_note` triggers *memory evolution*: the LLM may rewrite the context/links of neighbouring notes. Within an entry the step order is fixed by the protocol, so this is deterministic; across entries there is no interaction because stores are per-entry. Parallelise across entries only, never within one.
- **Concurrency**: start at `--workers 2` as with mem0 (Tier-1 TPM limits bit hard there), raise only if headroom is observed. Each worker gets its own store handle (`get_thread_memory` pattern) to avoid the Chroma/file-handle leak that killed mem0 run 1 at ~entry 127.

---

## 5. Files this plan produces

```
gaama/evals/memorybench/amem_validation/
  PLAN.md                    # this file
  amem_backend.py            # vendored-A-Mem loader + make_memory/amem_add/amem_search/amem_reset/
                             # get_thread_memory/format_notes; REUSES UsageMeter, CheckpointedRunMixin,
                             # wordcap from ../mem0_validation/mem0_backend.py (import, do not copy)
  webshopping_amem.py        # WebShoppingAmemEval(CheckpointedRunMixin, ws.WebShoppingSDKEval)
  group_travel_amem.py       # GroupTravelAmemEval(CheckpointedRunMixin, gt.GroupTravelSDKEval)
  progressive_search_amem.py # ProgressiveSearchAmemEval(...)
  run_amem.py                # CLI: --task {webshopping,group_travel,progressive_search}
                             #      --workers --fresh --config {stock,parity} --memory {on,off} --limit
  aggregate_amem.py          # Table-6 comparison + PASS/FAIL verdict (clone of aggregate_mem0.py)
  MANIFEST.md                # A-Mem commit, config, model ids, dataset paths, date, cost
  results/_reports/          # table6_<task>.md, run logs

third_party/amem/            # vendored A-Mem clone (git-ignored)

# raw per-step logs land in each task's own results dir, beside sdk/baseline/mem0:
<task>/data/results/amem/{evaluation_log.jsonl, checkpoint.jsonl, usage.json, MANIFEST.md}
```

`CheckpointedRunMixin` and `UsageMeter` are backend-agnostic — import them rather than forking. The one adaptation: the mixin's `_run_entry_clean` calls `mem0_reset`; parameterise it (or override `_run_entry_clean` in the A-Mem evals) to call `amem_reset`. Optional cleanup, not required: promote the generic helpers to `memorybench/_common/`.

---

## 6. Trace capture (per row, on top of the task's base schema)

Everything needed to diagnose a discrepancy without re-running:

`system="amem"`, `config="stock"|"parity"`, `k`, `evo_threshold`, `encoder`, `amem_num_hits`, `amem_hits` (note id, content, keywords, context, tags, score), `retrieved_words` (post-cap), `gold_in_retrieved` (task-specific substring diagnostic, as in `group_travel_mem0.py::_gold_in_hits`), `amem_add_ops` (notes created / evolved / links added, if the API exposes it), `latency_{search,answer,judge,add}_s`, plus the base fields (`entry_id`, `step_idx`, `ground_truth`, `hypothesis`, `reward`, `justification`, `retrieved_memory`, `memory_needed`).

For Web Shopping additionally log `category`, `domain`, `option_match`, and — the diagnostic that matters most — **`prior_products_in_retrieved`**: whether the retrieved text actually contains the products selected at earlier steps of *this* entry, and whether their attributes are stated correctly. That is what separates "A-Mem retrieved nothing useful" from "A-Mem retrieved a garbled version of the right thing."

---

## 7. Aggregation and the Table-6 comparison

`aggregate_amem.py` (clone `aggregate_mem0.py`) emits `results/_reports/table6_<task>.md` with, per half: reproduced mean, **entry-clustered 95% CI** (entries are the independent unit; steps within an entry are correlated), archived value, Δ, and PASS/FAIL against ±2.0 pp — plus the per-step series next to Appendix B's, and the `n` per step as a coverage check.

Comparators: for Travel, **re-aggregate the existing `sdk/` and `baseline/` logs — do not re-run GAAMA or Full-Context.** Re-aggregating them is also the harness sanity gate: it must reproduce Table 6's GAAMA 69.1/73.2 and FC 69.9/71.5 within ±0.3 pp (it did for the Mem0 validation). For WS and PS no local GAAMA/FC logs exist, so those comparisons are against Table 6 values and carry that caveat explicitly in the report.

---

## 8. Run procedure

### 8.1 Environment
- Funded `OPENAI_API_KEY` (the key archived in the repo was exhausted during the Mem0 runs; confirm balance before starting a long run).
- `third_party/amem/` cloned and pinned; `pip install -r third_party/amem/requirements.txt` **into an isolated venv** if its pins conflict with the repo env; record the resolved versions.
- Working dir: `gaama/evals/memorybench/amem_validation/`.

### 8.2 CLI
```
python run_amem.py --task webshopping       --workers 2 --config stock            # P0
python run_amem.py --task webshopping       --workers 2 --config stock --memory off   # P0 control
python run_amem.py --task webshopping       --workers 2 --config parity           # P0 ablation
python run_amem.py --task group_travel      --workers 2 --config stock            # P1
python run_amem.py --task progressive_search --workers 2 --config stock           # P2
python aggregate_amem.py --task <task>
```
Re-running the same command **resumes** from `checkpoint.jsonl`; `--fresh` starts over.

### 8.3 Sequence
0. **Smoke test (mandatory).** `--limit 3` on Web Shopping. Assert: A-Mem resolves to the vendored clone (§4.1); a note is written and retrieved; `retrieved_words ≤ 1000`; rows carry the full trace block; zero-hit steps ≈ 0. Cost < $0.20.
1. **P0 Web Shopping, stock** (150 entries / 900 steps). Then the two P0 diagnostics:
   - **memory-off control** — same harness, retrieval disabled at every step. If A-Mem's H2 (45.2) is at or below this control, A-Mem's memory is actively harmful, which is the paper's claim and would be confirmed rather than corrected.
   - **parity config** — bounds the encoder's contribution.
2. **Read the WS result before spending on P1/P2.** If the collapse does not reproduce, the paper's abstract claim about competitor degradation needs revisiting, and that is worth resolving first.
3. **P1 Group Travel** (270 / 1 869) + re-aggregate `sdk`/`baseline`.
4. **P2 Progressive Search** (221 / 1 641). Note answers carry `[123456]` citations — the harness's `_strip_citations` handles both sides; confirm it is applied on the A-Mem ingest path too.
5. `aggregate_amem.py` per task → verdict paragraph.

### 8.4 Robustness
If any reproduced half lands within 1 pp of the ±2.0 pp boundary, repeat that task once with a different seed/order and report both runs. For P0 specifically, a second repeat is cheap (~$2) and worth doing unconditionally given how much the paper leans on that cell.

---

## 9. Cost, time, risks

**Cost/time (gpt-4o-mini).** A-Mem writes are pricier than mem0's: each `add_note` costs one note-construction call plus, when evolution triggers, a further call over the retrieved neighbours — call it 1.5–2 LLM calls per step, against mem0's ~1. Measured mem0 reference: Group Travel 267 entries ≈ $3.55 and ~4.1 h at `workers=2`.

| Task | Steps | Est. calls | Est. cost | Est. wall clock @ workers=2 |
|---|---|---|---|---|
| Web Shopping (P0) | 900 | ~3.2–3.6 k | **$2–4** | 2–3 h |
| + control + parity | 1 800 | ~2.7 k | **$2–3** | 2–3 h |
| Group Travel (P1) | 1 869 | ~6.5–7.5 k | **$5–8** | 5–7 h |
| Prog. Search (P2) | 1 641 | ~5.5–6.5 k | **$4–7** | 4–6 h |
| **Total** | | | **≈ $15–22** | **2–3 days** of mostly unattended running |

The stock config's local MiniLM encoder costs nothing but needs a one-time model download (~90 MB) and adds CPU time; the parity config adds ~$0.10 of embeddings.

**Risks and mitigations**
1. **Namespace collision (§4.1)** — would silently produce a GAAMA run labelled A-Mem. Mitigated by vendoring + the import assertion + the smoke test. *Highest severity.*
2. **Unknown original config (§4.2)** — intrinsic to the gap. Mitigated by stock-primary + parity ablation + documenting the assumption. If reproduced ≠ archived, config is the prime suspect, and `k` / word-cap / `evo_threshold` are the knobs to sweep.
3. **Web Shopping pipeline ambiguity** — a materially different older WS pipeline exists at `evals/memorybench/webshopping/memorybench_pipeline.py` (instruction-wrapped memory question, no global-rules section, different answer template, skips the final-step ingest; judge identical). If the archived A-Mem WS run used *that* harness, part of any gap is protocol, not A-Mem. Mitigation: if the gaama-tree run disagrees with the archive by >2 pp, re-run WS under the old pipeline to bound the effect. This confound was already flagged for the Mem0 WS row.
4. **Evolution cost blow-up.** `evo_threshold` controls how often A-Mem rewrites neighbours; a low threshold on 6-step entries could multiply calls. Meter it in the smoke test and record `amem_add_ops` per row.
5. **Long-run fragility.** Mem0's run 1 died at ~entry 127 on leaked file handles, and two later runs died on exhausted credits. Mitigated by per-thread stores, per-entry fsync'd checkpointing, retry-with-backoff (all already in `mem0_backend.py`), and a credit check before starting.
6. **Judge noise near the band.** Mitigated by temp 0, entry-clustered CIs, and §8.4 repeats.
7. **A-Mem repo drift.** Pin the commit in `MANIFEST.md`; if the clone's API differs from what the runners assume, fix the runners, not the plan's claims.

**Deliberately not doing:** not re-running GAAMA or Full-Context where logs exist (re-aggregate); not re-implementing judges or prompts (import verbatim); not touching LoCoMo; not tuning A-Mem to look better or worse than the archive.

---

## 10. Definition of done

- `<task>/data/results/amem/evaluation_log.jsonl` exists for all three tasks with full row counts (900 / 1 869 / 1 641) and the §6 trace block.
- `results/_reports/table6_<task>.md` states, per half: reproduced value, entry-clustered 95% CI, archived value, Δ, PASS/FAIL, and whether the qualitative claim holds — with GAAMA/Full-Context re-aggregated from local logs where they exist and flagged as Table-6-sourced where they do not.
- An explicit verdict on the Web Shopping collapse: **real** (confirmed against the memory-off control) or **artefact** (with the reproduced numbers and the likely cause).
- A one-paragraph verdict per task: **Table 6 A-Mem row CONFIRMED** — now with archived per-step logs, closing the `verification_notes.md` provenance gap — **or CORRECTED**, with the numbers to replace it and the knock-on edits (two bolded "best" cells in Table 6, the Travel and Progressive Search prose in §5.5, and the abstract's "every competitor degrades" claim).
- `MANIFEST.md` + `usage.json` make the run reproducible and costed.

---

## Appendix A — source pointers

- **Archived A-Mem summaries:** `gaama/evals/memorybench/{group_travel,webshopping,progressive_search}/amem_results.txt`; Table-6 derivation in `paper/gaama-paper/review_response/verification_notes.md:49–53`, provenance caveat at `:67`.
- **Paper targets:** `paper/gaama-paper/gaama_paper_revised.tex` — Table 6 `tab:memorybench_merged`, protocol §5.5, A-Mem prose in the Travel / Web Shopping / Progressive Search paragraphs.
- **Harnesses to subclass:** `group_travel/group_travel_eval.py:230` (`GroupTravelSDKEval`; retrieve `:309`, ingest `:359–371`, judge `_score_itinerary:106`, answer `max_tokens=1024`); `webshopping/webshopping_eval.py:228` (`WebShoppingSDKEval`; per-entry store `entry_{category}` `:287`, `task_id=category` `:310`, judge `_score_product_selection:169`, answer `max_tokens=512`); `progressive_search/progressive_search_eval.py:184` (`ProgressiveSearchSDKEval`; judge `_score_answer:76`, `_strip_citations:71` applied at `:313`, answer `max_tokens=1024`).
- **Reference implementation to clone:** `../mem0_validation/{mem0_backend.py,group_travel_mem0.py,run_mem0.py,aggregate_mem0.py}`; `CheckpointedRunMixin` at `mem0_backend.py:276`, `UsageMeter` at `:199`, `get_thread_memory` at `:173`.
- **Prior validation for comparison:** `../mem0_validation/PLAN.md`, `HANDOFF.md`, and `results/_reports/table6_*.md` (all three Mem0 tasks reproduced below the paper's values).
- **A-Mem source:** paper at `paper/A-mem.pdf`; code `github.com/agiresearch/A-mem` (vendor to `third_party/amem/`).

## Appendix B — archived A-Mem per-step series (the reproduction target)

| Step | Travel (n) | Web Shopping (n) | Prog. Search (n) |
|---|---|---|---|
| 0 (no memory) | 0.6687 (270) | **0.8009 (150)** | 0.0068 (221) |
| 1 | 0.7073 (270) | 0.5954 (150) | 0.7068 (221) |
| 2 | 0.7159 (270) | 0.6827 (150) | 0.7208 (221) |
| 3 | 0.7347 (270) | 0.5035 (150) | 0.7448 (221) |
| 4 | 0.7480 (270) | 0.4198 (150) | 0.7565 (214) |
| 5 | 0.7484 (233) | 0.4319 (150) | 0.8071 (184) |
| 6 | 0.7581 (186) | — | 0.8239 (142) |
| 7 | 0.7643 (100) | — | 0.8320 (97) |
| 8–15 | — | — | 0.8154 (52), 0.8406 (32), 0.8684 (19), 0.7625 (8), 0.9750 (4), 0.8333 (3), 1.0000 (1), 1.0000 (1) |
| **Overall** | 0.7260 (1 869) | 0.5724 (900) | 0.6642 (1 641) |
| **Halves** | 71.9 / 75.5 | 63.9 / 45.2 | 73.2 / 82.0 |

Web Shopping by domain: baking 0.5166, beauty 0.5633, electronics 0.5667, grocery 0.6288, home 0.5864 (n=180 each) — a per-domain breakdown the re-run should also reproduce, and a useful second signal on whether the collapse is uniform or concentrated.
