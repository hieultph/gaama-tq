import sys, json, time
from pathlib import Path
repo=sys.argv[1]; cache=sys.argv[2]; N=int(sys.argv[3]) if len(sys.argv)>3 else 3
sys.path.insert(0, repo)
import tiktoken; enc=tiktoken.encoding_for_model('gpt-4o-mini')
import memory.openai_encoder as oe
_orig=oe.OpenAIVectorEncoder._embed
STATS={'calls':0,'tok':0}
def _wrapped(self, texts):
    STATS['calls']+=len(texts); STATS['tok']+=sum(len(enc.encode(t)) for t in texts)
    return _orig(self, texts)
oe.OpenAIVectorEncoder._embed=_wrapped
from memory.memory_builder import MemoryBuilder
from memory.query_engine import QueryEngine
b=MemoryBuilder(cache, llm_model="gpt-4o-mini", embedding_model="openai"); b.load()
qe=QueryEngine(b.trg,b.node_index,entity_session_map=None,entity_dia_map=None)
data=json.load(open(str(Path(repo)/"data"/"locomo10.json"),encoding='utf-8'))
qs=[q["question"] for q in data[0]["qa"] if q.get("category") in (1,2,3,4) and q.get("answer")][:N]
per=[]
for q in qs:
    STATS['calls']=0; STATS['tok']=0; t0=time.time()
    qe.query(q, top_k=15)
    per.append((STATS['calls'],STATS['tok'],time.time()-t0))
    print(f"  encodes={STATS['calls']:4d}  embed_tokens={STATS['tok']:6d}  ({time.time()-t0:.0f}s)", flush=True)
import statistics
print(f"MAGMA retrieval per query (n={len(per)}): encodes mean={statistics.mean(x[0] for x in per):.0f}  embed_tokens mean={statistics.mean(x[1] for x in per):.0f}")
