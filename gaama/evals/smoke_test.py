"""End-to-end smoke test against a built LoCoMo graph.

Exercises the real path -- live embeddings, KNN, graph expansion, PPR, packing,
word trimming, answer generation and GRAFT adequacy triage -- and asserts the
pack is non-empty and the word budget holds. The database is copied to a temp
directory first, so this never mutates an artifact.

    export GAAMA_SMOKE_DB=/path/to/locomo_memory_concept_graph.sqlite
    python evals/smoke_test.py

Costs a few cents. Needs OPENAI_API_KEY (or your configured provider).
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gaama.api.client import create_default_sdk
from gaama.config.settings import (
    SDKSettings, StorageSettings, LLMSettings, EmbeddingSettings,
)
from gaama.core import QueryFilters, RetrievalBudget
from gaama.services.interfaces import RetrieveOptions
from gaama.adapters.llm_factory import create_llm_adapter
from gaama.services.answer_from_memory import answer_from_memory, triage_sufficiency

SRC = Path(os.environ.get(
    "GAAMA_SMOKE_DB",
    Path(__file__).resolve().parents[1] / "evals/locomo/data/locomo_memory.sqlite",
))
if not SRC.exists():
    sys.exit(f"Set GAAMA_SMOKE_DB to a built LoCoMo graph (not found: {SRC})")
tmp = Path(tempfile.mkdtemp(prefix="gaama_smoke_"))
db = tmp / "memory.sqlite"
shutil.copy2(SRC, db)
print(f"copied frozen graph -> {db} ({db.stat().st_size/1e6:.1f} MB)\n")

settings = SDKSettings(
    storage=StorageSettings(sqlite_path=db, blob_root=tmp / "blobs"),
    llm=LLMSettings(provider="openai", model="gpt-4o-mini"),
    embedding=EmbeddingSettings(provider="openai", model="text-embedding-3-small"),
)
sdk = create_default_sdk(settings, agent_id="agent-locomo")
llm = create_llm_adapter(settings.llm)

filters = QueryFilters(agent_id="agent-locomo", user_id="locomo", task_id="conv-26")
budget = RetrievalBudget(max_facts=60, max_reflections=20, max_episodes=80)

QUESTIONS = [
    "When did Melanie get hurt?",
    "How many children does Caroline have?",
    "What hobbies does Melanie enjoy?",
]

ok = True
for q in QUESTIONS:
    for arm, kw in [("PPR 0.1", dict(ppr_score_weight=0.1, sim_score_weight=1.0,
                                     expansion_depth=2)),
                    ("Semantic", dict(semantic_only=True))]:
        pack = sdk.retrieve(q, RetrieveOptions(
            filters=filters, budget=budget, max_memory_words=1000, **kw))
        trimmed = pack.trim_by_words(1000, budget=budget)
        words = len(trimmed.to_text().split())
        print(f"[{arm:8s}] {q}")
        print(f"            facts={len(trimmed.facts):2d} refl={len(trimmed.reflections):2d} "
              f"eps={len(trimmed.episodes):2d} words={words}")
        if not (trimmed.facts or trimmed.episodes):
            print("            !! EMPTY PACK")
            ok = False
        if words > 1100:
            print(f"            !! word budget breached: {words}")
            ok = False
        if arm == "PPR 0.1":
            ans = answer_from_memory(q, trimmed, llm, model="gpt-4o-mini", temperature=0)
            print(f"            answer: {ans[:110]}")
            suff = triage_sufficiency(q, trimmed.to_text(), llm,
                                      model="gpt-4o-mini", temperature=0)
            print(f"            GRAFT triage sufficiency: {suff}")
    print()

shutil.rmtree(tmp, ignore_errors=True)
print("SMOKE TEST:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
