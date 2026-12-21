# GAAMA: Graph Augmented Associative Memory for Agents

Long-term memory for conversational agents. GAAMA builds a **concept-centric
typed knowledge graph** from conversation sessions and retrieves from it with
**edge-type-aware Personalized PageRank** combined with semantic similarity.
Retrieval makes no LLM call.

This is the reference implementation for the paper *GAAMA: Graph Augmented
Associative Memory for Agents* (Paul, Sharma, Sareen — Nagarro). Section
numbers below refer to the paper.

---

## Why a concept graph

Most conversational memory graphs are entity-centric: people, places and dates
become nodes. In a two-speaker conversation that is pathological — each speaker
accumulates hundreds of edges, and PPR mass leaving such a hub is spread so thin
it stops discriminating.

GAAMA's schema **deliberately has no entity or person node type**. Names and
dates live inside the text of episodes and facts, never as nodes. Topic
*concepts* provide the cross-cutting structure instead. Measured on LoCoMo-10:
the two speakers in an entity graph reach up to **336** neighbours per
conversation, while no concept node exceeds **28**.

---

## Architecture

### 1. Three-step graph construction (§3.1)

| Step | What happens | LLM? |
|---|---|---|
| **1. Episode preservation** | Each conversation turn is stored **verbatim** as an episode node — no summarization, no information loss. Consecutive episodes are chained with `NEXT` edges, including across session boundaries. | No |
| **2. Fact + concept extraction** | An LLM extracts self-contained atomic facts (linked to source episodes by `DERIVED_FROM`) and topic concepts (`HAS_CONCEPT` from episodes, `ABOUT_CONCEPT` from facts). Each fact gets a belief score in [0,1]. | Yes |
| **3. Reflection synthesis** | A second pass synthesizes higher-order insights across multiple facts, linked by `DERIVED_FROM_FACT`. | Yes |

**Four node types, five edge types.** Nothing else.

| Edge type | Source → Target | Semantics | PPR base weight |
|---|---|---|---|
| `NEXT` | Episode → Episode | Temporal succession of turns | 0.8 |
| `DERIVED_FROM` | Fact → Episode | Provenance | 0.8 |
| `DERIVED_FROM_FACT` | Reflection → Fact | Provenance | 0.5 |
| `HAS_CONCEPT` | Episode → Concept | Episode discusses topic | 0.8 |
| `ABOUT_CONCEPT` | Fact → Concept | Fact relates to topic | 0.8 |

Edges are stored directed but **traversed undirected** during retrieval, which
is what makes `fact → concept → fact` paths reachable.

### 2. Hybrid retrieval (§3.2)

1. **KNN + seed selection** — retrieve `2B` candidates by cosine similarity
   (`B` = total budget); the top `k=40` become PPR seeds, weighted by similarity
   and normalized into the teleport vector.
2. **Graph expansion** — traverse to depth `d=2` from the seeds; nodes the KNN
   missed are fetched and added to the candidate pool.
3. **Transition weights** — per-type base weight (table above), then per-source
   normalization so each row sums to 1.
4. **Personalized PageRank** — `α=0.6`, tolerance `1e-6`, at most 100
   iterations, with sink mass redistributed through the teleport vector. Scores
   are max-normalized to [0,1].
5. **Additive scoring** — both signals max-normalized, then

   ```
   score(n) = belief(n) · ( w_ppr · ppr(n) + w_sim · sim(n, q) )
   ```

   with `w_ppr = 0.1`, `w_sim = 1.0`. The low PPR weight lets graph structure
   *augment* semantic relevance rather than override it.

### 3. Memory packing (§3.3)

Nodes are bucketed by type with per-type caps (60 facts / 20 reflections /
80 episodes) so that episodes — which have naturally high similarity to
conversational queries — cannot displace facts. The pack is then trimmed
proportionally to a **1,000-word budget**, and episodes are ordered
chronologically.

> **Gotcha worth knowing:** `RetrievalBudget` is *both* the retrieval cap and
> the proportional trim weight. Raising `max_episodes` silently shrinks the word
> share of facts and reflections. On MemoryArena, raising `max_reflections`
> from 5 to 8 while also raising `max_episodes` to 240 **decreased** reflections
> in context from 2.47 to 1.42 per retrieval.

### 4. GRAFT — offline repair by answer memoization (§3.5)

Graph construction is one-time, so a fact the extractor missed stays missing.
GRAFT closes those gaps **between sessions**, adding no LLM call to the answer
path and never seeing a reference answer.

1. **Adequacy triage** — one short call judges whether the *retrieved memory*
   (not the finished answer, which is written to read confidently) contains
   what the question asks for. Flagged questions are queued.
2. **Bounded ReAct investigation** — a ReAct agent probes `search_memory` with
   sub-queries, naming the angle each turn (entity / temporal / concept /
   relational / episodic). Hard-bounded at **5 turns, one search each**, plus a
   no-progress guard that stops after two barren searches. On reaching a bound,
   one further call forces a decision.
3. **Grounded write-back** — the answer is memoized only if it clears three
   gates: confidence ≥ 0.6, an LLM entailment check against the cited nodes,
   and rejection of hedged statements and near-duplicates (cosine ≥ 0.90). What
   is written is **one ordinary fact node** with belief `min(0.80, confidence)`,
   plus `DERIVED_FROM` edges to cited episodes and `ABOUT_CONCEPT` edges to
   named concepts.

No new node or edge type is introduced, so a memoized answer participates in
ordinary retrieval and PPR traversal like any other fact — the graph becomes a
self-populating answer cache.

### Storage

SQLite for nodes, edges and the FTS5 index; [`sqlite-vec`](https://github.com/asg017/sqlite-vec)
for embeddings; a local blob store for raw trace archives.

---

## Install

```bash
pip install -e .          # core package
pip install -e ".[dev]"   # plus pytest
```

Requires Python ≥ 3.10. Set a credential for whichever provider you route to:

```bash
export OPENAI_API_KEY="sk-..."          # provider "openai"  (default)
export OPENROUTER_API_KEY="sk-or-..."   # provider "openrouter"
```

Chat and embeddings are routed independently, so you can run chat through
OpenRouter while embeddings stay on OpenAI. See `gaama/adapters/providers.py`.

---

## Quick start

```python
from pathlib import Path

from gaama.api.client import create_default_sdk
from gaama.config.settings import (
    SDKSettings, StorageSettings, LLMSettings, EmbeddingSettings,
)
from gaama.core import TraceEvent, RetrievalBudget, QueryFilters
from gaama.services.interfaces import CreateOptions, RetrieveOptions

settings = SDKSettings(
    storage=StorageSettings(
        sqlite_path=Path("./data/memory.sqlite"),
        blob_root=Path("./data/blobs"),
    ),
    llm=LLMSettings(provider="openai", model="gpt-4o-mini"),
    embedding=EmbeddingSettings(model="text-embedding-3-small"),
)

sdk = create_default_sdk(settings, agent_id="my-agent")

# 1. Ingest raw conversation turns
sdk._orchestrator.ingest([
    TraceEvent(event_type="message", actor="user",
               content="I visited the Eiffel Tower in Paris last week."),
    TraceEvent(event_type="message", actor="assistant",
               content="How was the view from the top?"),
], agent_id="my-agent")

# 2. Build the knowledge graph (episodes -> facts + concepts -> reflections)
sdk.create(CreateOptions(
    agent_id="my-agent", user_id="user-1", task_id="conv-1",
    max_tokens_per_chunk=500,
))

# 3. Retrieve with graph-augmented ranking
pack = sdk.retrieve(
    "Where did they travel?",
    RetrieveOptions(
        budget=RetrievalBudget(max_facts=60, max_reflections=20, max_episodes=80),
        filters=QueryFilters(agent_id="my-agent", user_id="user-1", task_id="conv-1"),
        ppr_score_weight=0.1, sim_score_weight=1.0,
        expansion_depth=2, max_memory_words=1000,
    ),
)
print(pack.to_text())
```

Set `semantic_only=True` on `RetrieveOptions` for the pure-KNN ablation arm
(no graph traversal, no PPR).

---

## Configuration

Paper configuration, reproduced in `gaama/evals/locomo/config.py`:

| Setting | Value |
|---|---|
| Models | `gpt-4o-mini` (extraction, generation, judging), temperature 0 |
| Embeddings | `text-embedding-3-small`, 1536-dim |
| PPR | `α=0.6`, ≤100 iterations, tol `1e-6`, depth `d=2`, `k=40` seeds |
| Scoring | `w_ppr=0.1`, `w_sim=1.0`, belief weighting **on** |
| Budget | 60 facts / 20 reflections / 80 episodes, 1,000 words |
| GRAFT | `I=5` turns, 1 search/turn (5 facts, 10 episodes, 600 words), confidence ≥ 0.6, dedup ≥ 0.90, belief cap 0.80 |

> **Note:** `LLMSettings` defaults to a current general-purpose model, *not* the
> paper's `gpt-4o-mini`. Always pass the model explicitly when reproducing
> results, or import the eval config.

**Belief weighting** is on by default and can be disabled with
`GAAMA_USE_NODE_BELIEF=0`. The published Semantic-vs-PPR ablation was run with
it **off on both arms**, so set it when reproducing that table.

---

## Results

### LoCoMo-10 (1,540 questions, mean reward %)

| System | Multi-hop | Temporal | Open Domain | Single Hop | Overall |
|---|---|---|---|---|---|
| A-Mem | 48.0 | 63.4 | 36.6 | 68.5 | 61.7 |
| Nemori | 49.4 | 45.0 | 36.8 | 57.4 | 52.1 |
| Mem0 | 72.8 | 44.6 | 43.4 | 79.2 | 68.6 |
| MAGMA | 51.9 | 63.5 | 41.7 | 75.4 | 66.5 |
| HyperMem | 62.2 | 53.4 | 47.0 | 68.7 | 63.0 |
| HippoRAG 2 | 71.1 | 72.7 | **47.9** | 86.0 | 78.2 |
| RAG baseline | 67.5 | 59.0 | 44.6 | 86.9 | 74.9 |
| **GAAMA** | 72.4 | **74.3** | 47.0 | 86.8 | 79.1 |
| **GAAMA + GRAFT** | **73.0** | 73.3 | 46.2 | **87.6** | **79.4** |

### Ablation

| Setting | Multi-hop | Temporal | Open Domain | Single Hop | Overall |
|---|---|---|---|---|---|
| Semantic (no graph) | 73.9 | 71.1 | 45.8 | 85.4 | 77.8 |
| Entity graph | 73.2 | 61.7 | 45.7 | 86.0 | 76.1 |
| **GAAMA (PPR=0.1)** | 72.4 | **74.3** | **47.0** | **86.8** | **79.1** |

Graph-augmented retrieval adds **+1.3 pp** over semantic ranking on the same
memory store, concentrated on temporal questions (+3.2 pp). Replacing the
concept layer with entity-relation triples costs **3.0 pp** (paired
*t*(9)=4.42, *p*=0.002) — mostly because only 3.4% of triples in context carry
a date, against 52.4% of GAAMA's facts.

### MemoryArena (mean reward %, cold-start step excluded)

| System | Travel Planner | Web Shopping | Prog. Search | Avg. |
|---|---|---|---|---|
| HippoRAG 2 | 69.4 | 62.9 | 2.4 | 44.9 |
| Mem0 | **72.6** | 68.9 | 69.9 | 70.4 |
| Nemori | 68.3 | 61.0 | 0.7 | 43.3 |
| A-Mem | 71.4 | 52.7 | 76.3 | 66.8 |
| Full-Context | 70.6 | 69.1 | 75.3 | 71.7 |
| **GAAMA** | 70.9 | **72.7** | **76.6** | **73.4** |

All systems receive at most 1,000 words of retrieved memory; GAAMA uses a
40 facts / 8 reflections / 240 episodes budget before that cap.

---

## Reproducing the paper

All runners live under `gaama/evals/`. They expect `gaama`'s parent directory on
`sys.path`, which `evals/locomo/config.py` arranges automatically.

```bash
# 1. Build the LoCoMo knowledge graph from locomo10.json
python evals/locomo/run_create_ltm.py

# 2. Main LoCoMo evaluation (retrieve -> answer -> judge)
python evals/locomo/run_eval.py

# 3. Ablation arms, all through one harness on one frozen graph
python evals/locomo/run_pass1_only.py --ppr 0.1 --workers 10          # full system
python evals/locomo/run_pass1_only.py --ppr 0.0 --workers 10          # expansion, no boost
python evals/locomo/run_pass1_only.py --semantic-only --workers 10    # no graph at all
python evals/locomo/run_pass1_only.py --ppr 0.1 --belief off          # ablation config

# 4. Paired comparison with bootstrap CIs between any two arms
python evals/locomo/compare_pass1_arms.py <arm_a_dir> <arm_b_dir> --label-a semantic --label-b ppr

# 5. GRAFT: triage -> bounded ReAct -> grounded write-back
python evals/locomo/run_graft_react.py --sample all --procs 5 --relax-dedup --paraphrase 3

# 6. Baselines (Mem0, A-Mem, HippoRAG 2, MAGMA, HyperMem) under GAAMA's judge
python evals/locomo/baselines/run_mem0_locomo_parity.py
python evals/locomo/baselines/compare_systems.py

# 7. MemoryArena
python evals/memorybench/group_travel/run_capped_budget.py --output my_run
python evals/memorybench/progressive_search/run_capped_budget.py --output my_run
python evals/memorybench/webshopping/run_capped_budget.py --output my_run

# 8. End-to-end sanity check on a built graph (a few cents)
GAAMA_SMOKE_DB=/path/to/graph.sqlite python evals/smoke_test.py
```

`run_pass1_only.py` replays only the pre-repair arm — live retrieval, 1,000-word
trim, plain answer, fractional-coverage judge — on its own copy of the database,
and asserts the graph holds no GRAFT facts before starting. About 10 minutes and
$0.60 per 1,540-question arm at 10 workers.

### Reproducibility notes

- **Where each published number came from.** Every GAAMA number in the paper was
  produced by *this* package, with one exception (the entity-graph ablation arm).

  | Paper row | Artifact | Produced by |
  |---|---|---|
  | GAAMA 72.4 / 74.3 / 47.0 / 86.8 / **79.1** | `evals/locomo/data/graft_react/run_log_all.json` (`baseline_*`, 79.08) | `run_graft_react.py`, pre-repair pass |
  | GAAMA + GRAFT 73.0 / 73.3 / 46.2 / 87.6 / **79.4** | same run, `final_*` (79.25) + paired-consistency correction | `run_graft_react.py`, post-repair pass |
  | Semantic 73.9 / 71.1 / 45.8 / 85.4 / **77.8** | `evals/locomo/data/results/semantic/` (77.76, n=1,526) | `run_semantic_parallel.py` |
  | Entity graph **76.1** | `evals/locomo/entity_ablation/ablation_summary_ppr01.json` (76.08) | a separate entity-graph builder, **not in this repo** |
  | MemoryArena **70.9 / 72.7 / 76.6** | `evals/memorybench/*/data/results/sdk_capped_b40r8e240/` | `run_capped_budget.py` |

  The GAAMA and GAAMA + GRAFT rows are the two passes of a single run, which is
  why the paper's caption says the unrepaired pass "scores 79.1 overall,
  matching the GAAMA row."

- **The GRAFT row carries one documented correction.** The raw post-repair pass
  scores 79.25. Two temporal questions produced byte-identical answers before
  and after repair, yet the judge flipped them 1 → 0; since identical text
  cannot be a causal GRAFT loss, their paired delta is set to zero, giving
  73.3 temporal / 79.4 overall. Scope and row-level detail:
  `data/graft_react/temporal_judge_noise_correction.json`.

- **The ablation table mixes runs.** Semantic was run 2026-04-19 over 1,526
  questions; the GAAMA column is the Sep run over 1,540. The paper's
  significance test is computed on the 1,526 questions common to both. Expect
  small discrepancies if you compare raw per-category means across those files
  rather than the paired subset.

- **Reproducing 79.1 today.** `run_pass1_only.py --ppr 0.1` scores **79.25** on
  the same frozen graph — a different draw of the same configuration, not a
  different system. See the next bullet for why that gap is not meaningful.
- **Judge noise sets the resolution floor.** Re-running an unchanged
  configuration moves the overall score by about 0.3 pp, and roughly 12% of
  untouched questions change reward between identical runs. Differences smaller
  than that are not interpretable as effects. That is why the GRAFT evaluation
  reports a matched toggle over the 470 questions whose retrieved memory
  actually changes, rather than an aggregate delta.
- **The ablation ran with belief weighting off on both arms.** Set
  `GAAMA_USE_NODE_BELIEF=0` to reproduce the ablation table; leave it on
  (the default) for the main results.

> **Always pass `--output` / `--out`** to the MemoryArena runners. Their
> `cleanup()` deletes everything in the default output directory.

---

## Tests

```bash
pytest                 # 117 tests, offline, no network calls

# End-to-end against a built graph (live API, costs a few cents)
GAAMA_SMOKE_DB=/path/to/locomo_memory_concept_graph.sqlite python evals/smoke_test.py
```

Coverage is deliberately weighted toward **claims the paper makes**:
`tests/test_schema.py` fails if the node/edge inventory or the GRAFT constants
drift from the paper; `tests/test_pagerank.py` checks Eq. 2–3 (row-stochastic
transitions, undirected traversal, sink-mass conservation, convergence);
`tests/test_retrieval.py` checks per-type caps, chronological episode order and
the word trim; `tests/test_graph_repair_agent.py` checks the ReAct loop bounds
and write-back gates.

---

## Repository layout

```
gaama/
├── adapters/           # Storage + provider adapters
│   ├── sqlite_memory.py    # Nodes, edges, FTS5
│   ├── sqlite_vector.py    # sqlite-vec embeddings, cosine KNN
│   ├── providers.py        # Provider registry (OpenAI, OpenRouter)
│   └── openai_llm.py, openai_embedding.py
├── api/client.py       # SDK construction and wiring
├── config/settings.py  # SDKSettings / LLMSettings / EmbeddingSettings
├── core/types.py       # MemoryNode, Edge, MemoryPack, RetrievalBudget, GRAFTConfig
├── infra/              # IDs, serialization, prompt loading, vector math
├── prompts/            # Prompt templates (one .md per call site)
├── services/
│   ├── ltm_creator.py          # §3.1 three-step construction
│   ├── ltm_retriever.py        # §3.2 retrieval, §3.3 packing
│   ├── pagerank.py             # Eq. 2-3
│   ├── llm_extractors.py       # Fact / concept / reflection extraction
│   ├── graph_repair_agent.py   # §3.5 GRAFT ReAct loop
│   ├── graft_writeback.py      # §3.5 grounded write-back gates
│   ├── answer_from_memory.py   # Answer generation + adequacy triage
│   └── orchestrator.py         # ingest / create / retrieve lifecycle
├── evals/              # LoCoMo + MemoryArena harnesses and baselines
├── tests/              # Offline test suite
└── archive/            # Superseded code, kept for provenance (not supported)
```

---

## Citation

See `CITATION.cff`.

## License

MIT — see `LICENSE`.
