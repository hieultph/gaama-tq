# Plan — Validate the paper's **Mem0** results on MemoryArena (MemoryBench)

**Folder:** `gaama/evals/memorybench/mem0_validation/`
**Status:** IMPLEMENTED & RUN — Group Travel P0 partial (126/270); blocked on OpenAI credits for the clean full re-run.

## Run log & preliminary finding (2026-09-25)

**Harness validated — sanity gate PASSED.** Re-aggregating the *existing* GAAMA + Full-Context Group Travel logs (full 270 entries) reproduces the paper's Table 6 cells to within 0.3 pp: **GAAMA 69.1/72.9** (paper 69.1/73.2), **Full-Context 69.9/71.3** (paper 69.9/71.5). The harness and half-split logic are faithful, so any mem0 gap is real, not an artifact.

**Mem0 preliminary (126/270 entries — INCOMPLETE): Q1–Q3 = 69.9, Q4–Q7 = 72.8, overall 71.3** — about **−5.7 / −3.9 pp below the paper's 75.6 / 76.7**, and mem0 does **not** beat GAAMA (71.0) or Full-Context (70.6); all three sit within ~1 pp per step. Directionally consistent with the 10-entry calibration (71.6/75.7). **If this holds on the full run, the paper's headline "Mem0 beats GAAMA on Travel Planner" does not reproduce — exactly the concern flagged in `review_response/verification_notes.md:67`.** Report: `results/_reports/table6_group_travel.md`.

**Two run-1 blockers:**
1. **File-handle leak — FIXED.** Creating one mem0 `Memory` per entry leaked Chroma+OpenAI httpx handles → `OSError: [Errno 24] Too many open files` killed entries ~127–270 (144 failures). Fix: `mem0_backend.get_thread_memory` binds **one reused `Memory` per worker thread** (per-thread on-disk store; per-entry isolation via `user_id=entry_<id>`), capping live clients at #workers. Import-revalidated across all three runners. *(Isolation is now logical via `user_id` rather than a physical per-entry DB — mem0 filters add/search by `user_id`, so no cross-entry leakage; supersedes §4.3's per-entry-store description.)*
2. **OpenAI credits exhausted — EXTERNAL BLOCKER.** The account hit `credit_balance_exhausted` (429) mid-run; the tail of the 126 completed entries may be embedding-degraded (a few `Failed to embed memory text` warnings). The clean full re-run needs credits added to the account.

**To finish:** add OpenAI credits → `python run_mem0.py --task group_travel --workers 4` (≈$4.5, ~55 min now the leak is fixed) → `python aggregate_mem0.py --task group_travel`. Then P1 Web Shopping, P2 Progressive Search (both staged & runnable).

---

## 1. Why this exists (the gap we are closing)

The GAAMA NeurIPS paper (`paper/gaama-paper/gaama_paper_neurips.tex`) reports **Mem0** as a baseline on all three MemoryArena tasks (Table 6, `tab:memorybench_merged`). On **Group Travel Planner the paper claims Mem0 is the single best system — beating GAAMA itself** (Mem0 75.6/76.7 vs GAAMA 69.1/73.2), and describes a clean monotone rise "from Q1 (74.6%) to Q7 (77.7%)."

The paper's own review-response verification notes flag that **these numbers have no reproducible artifact**:

> *"Mem0, Nemori, and Full-Context raw per-step files were not found in the archived `memorybench/*` folders (only A-Mem and HippoRAG `.txt` summaries are present)... **Mem0's 75.6/76.7 could not be independently re-derived here — verify against the Mem0 run logs before final submission.**"*
> — `paper/gaama-paper/review_response/verification_notes.md:67`

A repo-wide search confirms it: there is **no mem0 runner for MemoryBench anywhere** in the tree. mem0 has only ever been run on **LoCoMo** (`gaama/evals/locomo/baselines/eval_mem0_*.py`, `gaama/evals/locomo/luna_run/run_mem0_luna.py`). The MemoryArena Mem0 row is currently **unbacked**.

**Objective:** independently re-derive the Mem0 MemoryArena numbers under the paper's exact protocol, so the Table 6 Mem0 row is either **confirmed** (with archived per-step logs) or **corrected** before submission. The most load-bearing claim to settle is *"Mem0 beats GAAMA on Travel Planner."*

This is an experiment-driven validation, consistent with our eval discipline: **temp=0, thread params properly, reuse the exact judge prompt, and do not re-run baselines we already have** (see §7).

---

## 2. Validation targets (paper Table 6 + text)

Reward = fraction of reference key-info present in the hypothesis, ×100. Q0 excluded. Halves per the paper caption: Travel Q1–Q3 / Q4–Q7; Web Shopping Q1–Q2 / Q3–Q5; Progressive Search Q1–Q4 / Q5–Q8.

| Task | Reported **Mem0** (H1 / H2) | GAAMA (H1/H2) | Full-Context (H1/H2) | Qualitative claim to check |
|---|---|---|---|---|
| **Group Travel** (P0) | **75.6 / 76.7** | 69.1 / 73.2 | 69.9 / 71.5 | Mem0 is #1, **> GAAMA and > Full-Context**; per-step **Q1≈74.6 → Q7≈77.7** monotone rise |
| **Web Shopping** (P1) | **72.1 / 68.2** | 72.5 / 72.4 | 68.1 / 69.8 | Mem0 strong early, **declines** H1→H2 (72.1→68.2); GAAMA overtakes late |
| **Progressive Search** (P2) | **67.8 / 72.6** | 72.7 / 81.4 | 71.7 / 81.3 | Mem0 mid-pack, well below A-Mem/Full-Context; **rises** H1→H2 |

Cross-checks already in the repo (use them to prove the harness is faithful *before* trusting the new Mem0 number):
- `gaama/evals/memorybench/webshopping/amem_results.txt` → A-Mem overall **0.5724** (n=900); the paper's A-Mem Web Shopping halves are 63.9/45.2.
- `gaama/evals/memorybench/webshopping/hipporag_results.txt` → HippoRAG overall **0.6542** (n=900); paper 64.1/62.1.
- Group Travel GAAMA + Full-Context per-step logs already exist (`group_travel/data/results/{sdk,baseline}/evaluation_log.jsonl`, 1869 rows each) — re-aggregate, don't re-run.

**Decision rule.** For each task we call the Mem0 row **VALIDATED** iff both reproduced halves land within **±2.0 pp** of the reported cells *and* the qualitative claim holds (for Travel: Mem0 > GAAMA and > Full-Context on both halves, with a non-decreasing per-step trend). Otherwise we mark **DISCREPANCY** and report the reproduced numbers as the correction. ±2.0 pp is the paper's own estimate of LLM-judge + run-to-run retrieval noise (`gaama_paper_neurips.tex:345`, GRAFT noise rows ≈0.1–0.4 pp per category but 1–2 pp at the per-run level); we harden it with an optional repeat run (§8.4).

---

## 3. Scope, priority, and data availability

| Task | Dataset present? | Path | Priority | Notes |
|---|---|---|---|---|
| Group Travel | ✅ yes | `group_travel/data/group_travel_planner.jsonl` (270 entries, 1869 Qs) | **P0** | Fully runnable today. Holds the Mem0-beats-GAAMA claim. |
| Web Shopping | ⚠️ elsewhere | `evals/memorybench/webshopping/data.jsonl` (150 entries, 900 Qs) | **P1** | Point the runner at this path (no copy needed). gaama copy's `data/data.jsonl` is absent. |
| Progressive Search | ✅ staged | `progressive_search/data/progressive_search.jsonl` (221 entries, 1641 Qs, steps 0–15) | **P2** | **Unblocked 2026-09-25**: copied from a local MemoryArena checkout. Schema `{id, questions[], answers[]}` verified; per-step counts reproduce the paper's A-Mem 73.2/82.0 halves (source: MemoryArena, He et al. 2026, arXiv:2602.16313, [github.com/ZexueHe/MemoryArena](https://github.com/ZexueHe/MemoryArena)). |

We start and finish **P0 (Group Travel)** — it alone answers the headline question. P1 (Web Shopping) and P2 (Progressive Search) follow using the same runner; all three datasets are now staged and runnable.

---

## 4. Design principle — swap **only** the memory backend

The MemoryArena harness already isolates the variable we care about. `GroupTravelSDKEval.evaluate_entry` (`group_travel/group_travel_eval.py:284`) and its siblings differ from the systems around them in **exactly one place**: how memory is written and read. Everything else — dataset, per-step sequential protocol, prompt assembly, `llm.complete(...)` generation, and the LLM judge — is shared code.

So the Mem0 runner is a third evaluator class, `GroupTravelMem0Eval`, that is a **line-for-line clone of `GroupTravelSDKEval` with two substitutions**:

| Concern | GAAMA SDK (existing) | Mem0 (this plan) |
|---|---|---|
| **Write** (after every step) | `sdk.ingest([TraceEvent(content=f"{question}\n\nPlanned itinerary:\n{answer_text}")]); sdk.create(CreateOptions(...))` (`group_travel_eval.py:359`) | `mem0.add([{role:"user",content:question},{role:"assistant",content:f"Planned itinerary:\n{answer_text}"}], user_id=entry_scope)` |
| **Read** (Q1+) | `pack = sdk.retrieve(question, ..., max_memory_words=1000); retrieved_text = pack.to_text()` (`group_travel_eval.py:309`) | `hits = mem0.search(question, filters={"user_id":entry_scope}, top_k=50); retrieved_text = wordcap(join(hits), 1000)` |
| Prompt assembly | `f"{base_context}\n\n## Retrieved Memory\n{retrieved_text}\n\nQuestion:\n{question}"` | **identical** |
| Generation | `llm.complete(prompt, max_tokens=1024, model="gpt-4o-mini", temperature=0)` | **identical** |
| Judge / reward | `_score_itinerary(...)` (`group_travel_eval.py:106`) | **identical (imported)** |
| Result row schema | `entry_id, step_idx, person_name, ground_truth, hypothesis, reward, justification, retrieved_memory, memory_needed` | **identical + mem0 trace fields (§6)** |

**Everything the mem0 runner needs it imports from the existing task module** (`load_dataset`, `_format_base_context`, `_format_daily_plans`, `_extract_person_name`, `_score_itinerary`, `save_results_jsonl`, `compute_summary`). We do **not** reuse the LoCoMo `gaama_bridge.py` / `answer_from_memory.md` path — that is LoCoMo-specific; using it here would change the generation prompt and break comparability with the existing GAAMA/Full-Context Travel logs. The memorybench inline prompt is the controlled variable.

### 4.1 mem0 configuration (reconstructed from the LoCoMo baseline — the only mem0 config in the repo)

We do not know the exact config the paper's authors used for Mem0 on MemoryArena (that's part of what's missing). We reconstruct it from the repo's canonical LoCoMo mem0 config so it matches every controlled variable the paper fixes (GPT-4o-mini extraction, `text-embedding-3-small`, temp 0). **This assumption is documented as a risk (§9) and recorded in the run manifest.**

```python
# mem0_backend.py  — canonical config, mirrors gaama/evals/locomo/luna_run/run_mem0_luna.py:41
from mem0 import Memory   # mem0ai 2.0.15 (ambient install, Python 3.13)

def _cfg(store: Path) -> dict:
    return {
        "llm":      {"provider": "openai", "config": {"model": "gpt-4o-mini", "temperature": 0}},
        "embedder": {"provider": "openai", "config": {"model": "text-embedding-3-small"}},
        "vector_store": {"provider": "chroma",
                         "config": {"collection_name": "mem0_memarena", "path": str(store)}},
    }
    # No graph store (pure-vector mem0, exactly like the LoCoMo baseline).
    # No `version` key → mem0 default v1.1 return shape ({"results":[...]}); handle dict|list.
```

### 4.2 The two swap points, concretely

```python
# ---- WRITE: after scoring each step (replaces group_travel_eval.py:357-371) ----
answer_text = _format_daily_plans(answer)                       # imported from group_travel_eval
add_ops = mem.add(
    [{"role": "user", "content": question},
     {"role": "assistant", "content": f"Planned itinerary:\n{answer_text}"}],
    user_id=entry_scope,                                        # infer=True (default): mem0 LLM extraction ON
)

# ---- READ: Q1+ (replaces group_travel_eval.py:308-328) ----
raw = mem.search(question, filters={"user_id": entry_scope}, top_k=50)   # top_k, NOT limit (2.0.15!)
items = raw.get("results") if isinstance(raw, dict) else raw
hits  = [{"memory": it.get("memory") or it.get("text") or "",
          "score": it.get("score"), "id": it.get("id")} for it in (items or [])]
texts = [h["memory"] for h in hits if h["memory"]]
retrieved_text = _wordcap("\n".join(f"- {t}" for t in texts), MAX_MEMORY_WORDS)   # 1000-word budget parity
# then the SAME prompt/generation/judge as GroupTravelSDKEval
```

Critical correctness notes (from the LoCoMo baseline post-mortem):
- **Use `top_k=50`, never `limit=`.** In mem0 2.0.15 `search(query, *, top_k=20, ...)`; `limit=` silently falls into `**kwargs` and is ignored → you'd secretly retrieve only 20. This bug lived in the older LoCoMo baselines and was fixed in `run_mem0_luna.py:127`.
- **`_wordcap(text, 1000)`** enforces the paper's 1000-word context budget so the answer-gen context is byte-comparable to GAAMA's (`max_memory_words=1000`). Without it, mem0 and GAAMA would answer under different budgets and the comparison would be invalid.
- **`filters=` must carry `user_id`/`agent_id`/`run_id`** (mem0 rejects top-level `user_id=`).

### 4.3 Per-entry isolation & concurrency (matches "each entry gets an independent memory database")

- **Isolation:** one mem0 `Memory` instance **per entry**, with its own on-disk Chroma store `store = mem0_root / f"entry_{entry_id}"` **and** `entry_scope = f"entry_{entry_id}"` as the `user_id`. Belt-and-suspenders: separate store *and* scoped filter guarantee zero cross-entry leakage, exactly like the SDK's per-entry `entry_{id}_{DB_NAME}.sqlite`.
- **Concurrency:** mem0's embedding path is not concurrency-safe *within* an instance, but steps within an entry are already sequential. Cross-entry we use a **modest** `ThreadPoolExecutor` (default `--workers 4`, vs the SDK's 10) because mem0/Chroma keep process-global state; if any instability appears, drop to `--workers 1` (serial). This is configurable and logged. Within an entry, `add`/`search` run serially by construction.
- **infer=True** (mem0's default LLM extraction) is the canonical setting — it *is* the "incremental extraction and LLM-driven updates" the paper credits for Mem0's Travel strength. We also run an **`--no-infer` ablation** (raw storage) because LLM extraction can mangle structured itinerary fields (hotel/restaurant names); comparing the two tells us whether extraction helps or hurts on this task and guards against a config mismatch explaining any gap.

---

## 5. Files this plan produces

```
gaama/evals/memorybench/mem0_validation/
├── PLAN.md                     # this document
├── mem0_backend.py             # _cfg(store); Mem0Store wrapper: add(), search()->hits, _wordcap(); usage meter
├── group_travel_mem0.py        # GroupTravelMem0Eval  (clone of GroupTravelSDKEval; imports its judge/formatters)
├── webshopping_mem0.py         # WebShoppingMem0Eval   (clone of WebShoppingSDKEval)
├── progressive_search_mem0.py  # ProgressiveSearchMem0Eval (clone of ProgressiveSearchSDKEval)
├── run_mem0.py                 # CLI dispatcher (see §8)
├── aggregate_mem0.py           # builds the paper-Table-6 comparison from raw logs (see §7)
├── MANIFEST.md                 # written by each run: mem0 version, config, git rev, args, cost, timestamp
└── results/
    └── _reports/
        ├── table6_mem0_comparison.md   # reproduced vs reported, per task, PASS/FAIL
        ├── per_step.csv                # Q1..Q7 trajectory per system
        └── usage.json                  # tokens + $ per task

# raw per-step logs land under each task's own results dir (so compute_summary + the
# archived A-Mem/HippoRAG summaries line up):
group_travel/data/results/mem0/evaluation_log.jsonl
webshopping/data/results/mem0/evaluation_log.jsonl
```

---

## 6. Results & trace capture (the "capture everything" requirement)

Every question-step writes **one JSON line** to `<task>/data/results/mem0/evaluation_log.jsonl`. The schema is the harness's row **plus** a mem0 trace block, so `compute_summary` still works unchanged *and* every retrieval/generation/judge decision is fully reconstructable offline.

```jsonc
{
  // --- base fields (identical to GroupTravelSDKEval rows; compute_summary reads these) ---
  "entry_id": 12, "step_idx": 3, "person_name": "Eric",
  "ground_truth": [ ...day dicts... ],
  "hypothesis": "Day 1: ...",              // model itinerary
  "reward": 0.78,                           // _score_itinerary reward (0..1)
  "justification": "6/8 GT items present; missed dinner ...",
  "retrieved_memory": "- ...\n- ...",       // the exact 1000-word-capped block put in the prompt
  "memory_needed": true,                    // step_idx > 0

  // --- mem0 trace block (new; for diagnosis, not scored) ---
  "system": "mem0", "infer": true, "top_k": 50,
  "mem0_hits": [ {"memory":"Eric prefers ...","score":0.42,"id":"..."}, ... ],  // full ranked search result
  "mem0_num_hits": 17,
  "retrieved_words": 640,                   // post-cap word count (audit budget parity)
  "gold_in_retrieved": true,                // heuristic: any GT field-value substring present in hits (miss diagnosis)
  "mem0_add_ops": [ {"event":"ADD","memory":"..."}, {"event":"UPDATE","id":"...","memory":"..."} ],  // what mem0 wrote this step
  "prompt_chars": 5123,
  "latency_search_s": 0.31, "latency_answer_s": 2.10, "latency_judge_s": 0.90,
  "openai_calls": {"answer":1, "judge":1}   // mem0's own extraction calls counted separately in usage.json
}
```

Why each trace field earns its place:
- `mem0_hits` + `gold_in_retrieved` reproduce the LoCoMo Cat3 failure-diagnosis (retrieval-miss vs generation-miss vs abstention). If reproduced Mem0 < reported, this tells us *why* (bad retrieval? mangled facts? the model abstaining?).
- `mem0_add_ops` exposes mem0's LLM-driven UPDATE/DELETE behavior — the exact mechanism the paper credits for Travel; we can see whether it consolidates itineraries or clobbers them.
- `retrieved_words` audits that the 1000-word budget parity actually held.
- latencies + `usage.json` give the cost/latency line the paper also reports for baselines.

Alongside the JSONL, each run also emits:
- **console** — the harness's live `+/~/-` per-step markers and `REWARD SUMMARY` block (free, via imported `compute_summary`).
- **`MANIFEST.md`** — `mem0.__version__`, the full config dict, `--infer/--no-infer`, `top_k`, workers, dataset path + entry count, wall-clock, total tokens/$; so the run is reproducible and the "reconstructed config" assumption is on the record.
- **usage meter** — monkeypatch OpenAI `Completions.create`/`Embeddings.create` (as `gaama/evals/locomo/entity_ablation/measure_mem0.py:21` does) to count mem0's *extraction* tokens separately from answer/judge tokens.

---

## 7. Aggregation & the Table-6 comparison (`aggregate_mem0.py`)

Reads the three raw logs — `mem0/`, `sdk/` (existing GAAMA), `baseline/` (existing Full-Context) — **from disk** (source of truth; never a cached summary, mirroring `aggregate_luna.py`) and produces one comparison in the paper's shape.

For each system it computes, **excluding Q0** (`step_idx==0`), to match "mean reward averaged across all steps (excluding Q0)":
- **Halves** — Travel: H1 = mean over `step_idx∈{1,2,3}`, H2 = `{4,5,6,7}`; Web: H1=`{1,2}`, H2=`{3,4,5}`; Prog: H1=`{1,2,3,4}`, H2=`{5,6,7,8}`. (Entries with fewer steps simply contribute to the steps they have — same as `compute_summary`'s by-step, which the 1869/900 row counts already reflect.)
- **Per-step trajectory** Q1..Q7 (validates the "74.6 → 77.7" monotone claim).
- **Overall** (Q0-excluded) and, for context, Q0-included.

Output `results/_reports/table6_mem0_comparison.md`:

```
Group Travel Planner (Q0 excluded)             H1(Q1-3)   H2(Q4-7)   verdict
  Mem0  (reproduced, this run)                   xx.x       xx.x
  Mem0  (paper Table 6)                          75.6       76.7
  Δ (reproduced − reported)                      +/-        +/-      PASS/FAIL (|Δ|≤2.0)
  GAAMA (re-aggregated from results/sdk)         69.1?      73.2?              # sanity vs paper
  Full-Context (re-aggregated results/baseline)  69.9?      71.5?
  Claim "Mem0 > GAAMA & > Full-Context": {holds|broken}
```

Sanity gate: if re-aggregating the **existing** GAAMA/Full-Context logs does **not** reproduce the paper's 69.1/73.2 and 69.9/71.5, the harness or split is off — fix that before interpreting the Mem0 number. (This is also how we'd surface the separate, already-known Table 3 per-category discrepancy if it bleeds into Table 6.)

---

## 8. Run procedure

### 8.1 Environment
- `OPENAI_API_KEY` set (only secret needed; both GAAMA's adapter and mem0's OpenAI provider read it).
- `mem0ai==2.0.15` present (ambient). Record `mem0.__version__` in MANIFEST. Optional `pip install "mem0ai[nlp]"` to silence spaCy warnings (not required; Chroma runs semantic-only, BM25 disabled — same as the LoCoMo runs).
- Run from the task-aware dispatcher so imports resolve (`_REPO_ROOT` = 4 parents up, per the existing modules).

### 8.2 CLI (`run_mem0.py`)
```
python run_mem0.py --task group_travel [--limit N] [--workers 4] [--top-k 50] \
                   [--infer/--no-infer] [--output mem0] [--eval-model gpt-4o-mini]
python run_mem0.py --task webshopping  --data ../../../evals/memorybench/webshopping/data.jsonl ...
```
Mirrors `group_travel/run_eval.py`: `load_dataset` → build `GroupTravelMem0Eval(...)` → `.run(dataset)` → `compute_summary`. `--limit` slices entries for calibration.

### 8.3 Sequence
1. **Harness-faithfulness gate (no new LLM spend):** run `aggregate_mem0.py` on the *existing* `sdk/` + `baseline/` Travel logs; confirm GAAMA≈69.1/73.2 and Full-Context≈69.9/71.5. Also confirm Web Shopping `amem_results.txt`/`hipporag_results.txt` overalls (0.5724 / 0.6542) are consistent with the paper halves. Green ⇒ the harness reproduces known rows ⇒ trust it for Mem0.
2. **Calibrate Mem0:** `--task group_travel --limit 10 --workers 1`. Eyeball 3–4 traces: are `mem0_hits` sensible? did `add` produce reasonable ADD/UPDATE ops? is `retrieved_words ≤ 1000`? Estimated < $0.50.
3. **Full P0 run:** `--task group_travel --workers 4`. Writes `group_travel/data/results/mem0/evaluation_log.jsonl` (target 1869 rows).
4. **Ablation:** `--task group_travel --no-infer --output mem0_noinfer` (raw storage). Compare to isolate the effect of mem0's extraction on structured itineraries.
5. **Aggregate + verdict:** `aggregate_mem0.py` → `table6_mem0_comparison.md`. Apply §2 decision rule.
6. **P1 Web Shopping:** repeat 2–5 with `--task webshopping` (900 rows; compare vs in-repo A-Mem/HippoRAG summaries too).
7. **P2 Progressive Search:** blocked — see §3/§9.

### 8.4 Robustness (optional but recommended for a claim this consequential)
Because the verdict hinges on a ±2 pp band and the judge is stochastic-in-practice, re-run **Group Travel** a second full time (or a fixed 40-entry subset 3×) and report **mean ± spread** of the halves. If the reported 75.6/76.7 sits inside reproduced mean ± spread, the claim stands; if it's several σ above, the paper number is an outlier/unreproducible.

---

## 9. Cost, time, risks, assumptions

**Cost/time (estimate, GPT-4o-mini).** Basis: LoCoMo mem0 build ≈ 19 extraction calls / 172k in / $0.031 for a 419-utterance conversation (`gaama/evals/locomo/entity_ablation/mem0_measure.txt`); MemoryArena entries are far smaller (5–8 one-turn adds). Per Travel entry ≈ 5–8 `add` (each ≥1 extraction call) + per step 1 answer + 1 judge. 270 entries ≈ 1869×(answer+judge) + ~1.6k extraction calls ≈ 5–6k gpt-4o-mini calls ⇒ **≈ $3–6, ~1–3 h at workers=4**. Web Shopping (900 steps) ≈ **$2–4**. Whole validation < **$15** and well under a day. (Cross-check against the LoCoMo run-plan's per-system ≈$1.26 mem0 figure, scaled up for MemoryArena's larger step count.)

**Risks & mitigations:**
1. **Reconstructed mem0 config (biggest risk).** The paper's exact Mem0 MemoryArena config is unknown; we mirror the LoCoMo baseline (gpt-4o-mini/`text-embedding-3-small`/Chroma/`infer=True`/`top_k=50`/1000-word cap). If reproduced ≠ reported, a config mismatch (graph store on? different top_k? no word cap?) is the prime suspect — the `--no-infer` ablation and the `top_k`/word-cap knobs let us sweep it. **Document the assumption in MANIFEST; this is intrinsic to a validation whose target had no logs.**
2. **Extraction mangling structured fields.** `infer=True` may paraphrase hotel/restaurant names, hurting the field-coverage judge. Diagnosed via `gold_in_retrieved` + the `--no-infer` ablation.
3. **Concurrency instability** in mem0/Chroma. Mitigated by per-entry stores + low workers + serial fallback.
4. **Version drift.** mem0 2.0.15 pinned in MANIFEST; the `top_k` vs `limit` trap already handled.
5. **Judge noise** near the ±2 pp band. Mitigated by temp=0 and the §8.4 repeat.
6. ~~**Progressive Search has no dataset**~~ **RESOLVED 2026-09-25** — dataset located on-machine (sibling checkout) and staged at `progressive_search/data/progressive_search.jsonl` (221 entries, 1641 Qs). Provenance = MemoryArena, He et al. 2026 (arXiv:2602.16313). Note answers carry `[123456]` citations → handled by the harness's `_strip_citations`.
7. **Web Shopping gaama-copy data absent.** Point `--data` at `evals/memorybench/webshopping/data.jsonl` (same schema) — no duplication.

**Deliberately NOT doing** (efficiency / avoiding redundant baselines): not re-running GAAMA or Full-Context (logs exist — re-aggregate); not re-implementing the judge or generation prompt (imported verbatim); not touching LoCoMo.

---

## 10. Definition of done

- `run_mem0.py` produces `group_travel/data/results/mem0/evaluation_log.jsonl` (1869 rows) and, for P1, `webshopping/data/results/mem0/evaluation_log.jsonl` (900 rows), each with the full trace block in §6.
- `results/_reports/table6_mem0_comparison.md` states, per task: reproduced H1/H2, Δ vs paper, PASS/FAIL, and whether the qualitative claim holds — with GAAMA/Full-Context re-aggregated from existing logs in the same table.
- A one-paragraph verdict: **Table 6 Mem0 row CONFIRMED** (attach the now-archived per-step logs) **or CORRECTED** (give the reproduced numbers to replace 75.6/76.7 etc.), directly answering the `verification_notes.md:67` action item.
- `MANIFEST.md` + `usage.json` make the run reproducible and costed.

---

## Appendix A — key source pointers

- Paper targets: `paper/gaama-paper/gaama_paper_neurips.tex` — Table 6 `:452`, protocol `:441`, Mem0 Travel prose `:479`.
- Gap/why: `paper/gaama-paper/review_response/verification_notes.md:46` (W3) and `:67` (the Mem0 caveat).
- Harness to clone: `gaama/evals/memorybench/group_travel/{group_travel_eval.py,config.py,run_eval.py}`; retrieval swap at `group_travel_eval.py:308-328`, write swap at `:357-371`, judge `:106`.
- Web Shopping harness: `gaama/evals/memorybench/webshopping/webshopping_eval.py` (judge `_score_product_selection`, attribute coverage); data at `evals/memorybench/webshopping/data.jsonl`.
- mem0 reference impl: `gaama/evals/locomo/luna_run/run_mem0_luna.py` (config `:41`, add `:82`, **`top_k` search `:127`**); usage meter `evals/locomo/entity_ablation/measure_mem0.py:21`.

## Appendix B — reported Table 6 (all systems, for the aggregator's context)

| System | Travel H1/H2 | WebShop H1/H2 | ProgSearch H1/H2 |
|---|---|---|---|
| HippoRAG | 69.4 / 69.6 | 64.1 / 62.1 | 2.4 / 2.2 |
| **Mem0** | **75.6 / 76.7** | **72.1 / 68.2** | **67.8 / 72.6** |
| Nemori | 67.9 / 68.7 | 60.7 / 61.3 | 0.7 / 0.6 |
| A-Mem | 71.9 / 75.5 | 63.9 / 45.2 | 73.2 / 82.0 |
| Full-Context | 69.9 / 71.5 | 68.1 / 69.8 | 71.7 / 81.3 |
| GAAMA (ours) | 69.1 / 73.2 | 72.5 / 72.4 | 72.7 / 81.4 |
