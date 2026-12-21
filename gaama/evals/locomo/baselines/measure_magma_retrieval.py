"""Time MAGMA retrieval (QueryEngine.query) from the PERSISTED cache — one conv, no rebuild."""
from __future__ import annotations
import sys
import os
import json, shutil, statistics, sys, time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
REPO = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(
    os.environ.get("MAGMA_REPO")
    or sys.exit("Set MAGMA_REPO to your MAGMA checkout"))
SID = "conv-26"; N = 10
CACHE = _HERE / "data" / "magma_cache" / SID

# count any OpenAI API calls during retrieval (expect 0 — MAGMA uses local MiniLM)
import openai
class C: chat = emb = 0
_oc = openai.resources.chat.completions.Completions.create
openai.resources.chat.completions.Completions.create = lambda self,*a,**k: (setattr(C,'chat',C.chat+1) or _oc(self,*a,**k))
_oe = openai.resources.embeddings.Embeddings.create
openai.resources.embeddings.Embeddings.create = lambda self,*a,**k: (setattr(C,'emb',C.emb+1) or _oe(self,*a,**k))

sys.path.insert(0, str(REPO))
# ensure dataset file present for MAGMA's loader
gaama_data = Path(__file__).resolve().parents[1] / "locomo10.json"
(REPO / "data").mkdir(exist_ok=True)
if not (REPO / "data" / "locomo10.json").exists():
    shutil.copy2(gaama_data, REPO / "data" / "locomo10.json")
# apply the OpenAI-encoder parity shim (cache was built with text-embedding-3-small, dim 1536)
shim = _HERE / "shims" / "magma_openai_encoder.py"
shutil.copy2(shim, REPO / "memory" / "openai_encoder.py")
EMB = "openai"

from load_dataset import load_locomo_dataset
from memory.memory_builder import MemoryBuilder
from memory.query_engine import QueryEngine

dpath = REPO / "data" / "locomo10.json"
samples = load_locomo_dataset(str(dpath))
raw_ids = [s["sample_id"] for s in json.loads(dpath.read_text(encoding="utf-8"))]
idx = raw_ids.index(SID)
sample = samples[idx]

t0 = time.perf_counter()
builder = MemoryBuilder(str(CACHE), llm_model="gpt-4o-mini", embedding_model=EMB)
assert (CACHE / "graph.json").exists(), f"no cached graph at {CACHE}"
builder.load()
qe = QueryEngine(builder.trg, builder.node_index, entity_session_map=None, entity_dia_map=None)
print(f"loaded MAGMA cache for {SID} in {time.perf_counter()-t0:.1f}s")

qa_all = [qa for qa in sample.qa if getattr(qa, "category", None) in (1, 2, 3, 4)
          and (getattr(qa, "final_answer", None) or getattr(qa, "answer", None))][:N]

# warmup
q0 = getattr(qa_all[0], "question", "")
print("warmup query...", flush=True)
qe.query(q0, top_k=15)
print("warmup done", flush=True)
ts = []
for i, qa in enumerate(qa_all):
    q = getattr(qa, "question", "")
    cat = getattr(qa, "category", 1)
    top_k = 30 if cat == 1 else 15
    t = time.perf_counter(); qe.query(q, top_k=top_k); dt = time.perf_counter() - t
    ts.append(dt)
    print(f"  q{i+1}/{len(qa_all)} {dt*1000:.0f}ms", flush=True)
s = sorted(ts); n = len(ts)
print(f"MAGMA retrieval n={n} mean={statistics.mean(ts)*1000:.0f}ms p50={s[n//2]*1000:.0f}ms "
      f"p95={s[int(n*0.95)]*1000:.0f}ms min={min(ts)*1000:.0f}ms max={max(ts)*1000:.0f}ms | "
      f"OpenAI chat calls/q={C.chat/n:.1f} openai-embed/q={C.emb/n:.1f} (embeds locally via MiniLM)")
