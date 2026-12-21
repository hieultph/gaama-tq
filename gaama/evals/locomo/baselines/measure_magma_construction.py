"""Measure MAGMA construction token usage (input/output) + latency for one conv.

Rebuilds MAGMA memory for conv-26 into a TEMP cache (does not touch the persisted
cache used for retrieval timing), capturing real OpenAI API token usage.
"""
from __future__ import annotations
import sys
import os
import json, shutil, sys, time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
REPO = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(
    os.environ.get("MAGMA_REPO")
    or sys.exit("Set MAGMA_REPO to your MAGMA checkout"))
SID = "conv-26"
TMP = _HERE / "data" / "magma_cache_tokmeasure" / SID

import openai
class C: chat = emb = 0; in_t = out_t = emb_tok = 0; chat_s = emb_s = 0.0
_oc = openai.resources.chat.completions.Completions.create
def _pc(self, *a, **k):
    t0 = time.perf_counter(); r = _oc(self, *a, **k); C.chat_s += time.perf_counter()-t0; C.chat += 1
    u = getattr(r, "usage", None)
    if u: C.in_t += getattr(u, "prompt_tokens", 0) or 0; C.out_t += getattr(u, "completion_tokens", 0) or 0
    return r
openai.resources.chat.completions.Completions.create = _pc
_oe = openai.resources.embeddings.Embeddings.create
def _pe(self, *a, **k):
    t0 = time.perf_counter(); r = _oe(self, *a, **k); C.emb_s += time.perf_counter()-t0; C.emb += 1
    u = getattr(r, "usage", None)
    if u: C.emb_tok += getattr(u, "total_tokens", 0) or 0
    return r
openai.resources.embeddings.Embeddings.create = _pe

sys.path.insert(0, str(REPO))
(REPO / "data").mkdir(exist_ok=True)
if not (REPO / "data" / "locomo10.json").exists():
    shutil.copy2(Path(__file__).resolve().parents[1] / "locomo10.json", REPO / "data" / "locomo10.json")
shutil.copy2(_HERE / "shims" / "magma_openai_encoder.py", REPO / "memory" / "openai_encoder.py")

from load_dataset import load_locomo_dataset
from memory.memory_builder import MemoryBuilder

SESS = int(sys.argv[2]) if len(sys.argv) > 2 else 2  # sessions to build for extrapolation

dpath = REPO / "data" / "locomo10.json"
samples = load_locomo_dataset(str(dpath))
raw_ids = [s["sample_id"] for s in json.loads(dpath.read_text(encoding="utf-8"))]
sample = samples[raw_ids.index(SID)]

sessions = sample.conversation.sessions
all_keys = sorted(sessions.keys())
turns_full = sum(len(sessions[k].turns) for k in all_keys)
# truncate to first SESS sessions
keep = all_keys[:SESS]
turns_built = sum(len(sessions[k].turns) for k in keep)
for k in all_keys[SESS:]:
    del sessions[k]

if TMP.exists(): shutil.rmtree(TMP)
TMP.mkdir(parents=True, exist_ok=True)
t0 = time.perf_counter()
builder = MemoryBuilder(str(TMP), llm_model="gpt-4o-mini", embedding_model="openai")
builder.build_memory(sample); builder.save()
wall = time.perf_counter() - t0

P_IN, P_OUT, P_EMB = 0.15, 0.60, 0.02
scale = turns_full / turns_built if turns_built else 0
def ex(x): return int(round(x * scale))
cost_built = C.in_t/1e6*P_IN + C.out_t/1e6*P_OUT + C.emb_tok/1e6*P_EMB
print(f"\n=== MAGMA construction — MEASURED on first {SESS} sessions of {SID} ===")
print(f"turns built={turns_built}  (full conv turns={turns_full}, scale x{scale:.2f})")
print(f"MEASURED: LLM calls={C.chat} input_tok={C.in_t} output_tok={C.out_t} embed_tok={C.emb_tok} "
      f"wall={wall:.0f}s cost=${cost_built:.4f}")
print(f"per-turn: calls={C.chat/turns_built:.2f} in_tok={C.in_t/turns_built:.0f} out_tok={C.out_t/turns_built:.0f}")
print(f"\n=== EXTRAPOLATED to full {SID} ({turns_full} turns) ===")
print(f"~LLM calls={ex(C.chat)}  ~input_tok={ex(C.in_t)}  ~output_tok={ex(C.out_t)}  ~embed_tok={ex(C.emb_tok)}  "
      f"~cost=${cost_built*scale:.4f}")
