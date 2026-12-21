"""Evaluate Mem0 on ALL categories (1-4) under GAAMA's protocol, reusing the
already-built Mem0 stores (no rebuild). Serial mem0.search (embedding path is not
concurrency-safe), parallel GAAMA answer+judge via gaama_bridge.
"""
from __future__ import annotations
import json, statistics, sys, time
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[3]
sys.path.insert(0, str(_HERE))
from common import gaama_bridge as gb

DATA = _REPO / "evals" / "locomo" / "locomo10.json"
STORE_ROOT = _HERE / "data" / "mem0_cat3_stores"   # reuse the stores built for Cat3
SAMPLE_IDS = ["conv-26","conv-30","conv-41","conv-42","conv-43","conv-44","conv-47","conv-48","conv-49","conv-50"]
CATS = {1,2,3,4}
from mem0 import Memory

def _cfg(store):
    return {"llm":{"provider":"openai","config":{"model":"gpt-4o-mini","temperature":0}},
            "embedder":{"provider":"openai","config":{"model":"text-embedding-3-small"}},
            "vector_store":{"provider":"chroma","config":{"collection_name":"mem0_locomo","path":str(store)}}}

def main():
    data={d["sample_id"]:d for d in json.loads(DATA.read_text(encoding="utf-8"))}
    all_res=[]
    for sid in SAMPLE_IDS:
        store=STORE_ROOT/sid
        m=Memory.from_config(_cfg(store))
        qa_all=[q for q in data[sid].get("qa",[]) if q.get("category") in CATS and q.get("answer")]
        t0=time.time()
        # Phase A: serial retrieval
        retrieved=[]
        for idx,qa in enumerate(qa_all):
            try:
                r=m.search(qa["question"], filters={"user_id":sid}, limit=50)
                items=r.get("results") if isinstance(r,dict) else r
                texts=[(it.get("memory") or it.get("text") or "") for it in (items or [])]
                retrieved.append((idx,qa,[t for t in texts if t]))
            except Exception as e:
                print(f"  [search err {sid}:{idx}] {e}",flush=True)
        # Phase B: parallel answer+judge
        def _one(item):
            idx,qa,texts=item
            return gb.eval_question(sid, idx, qa["category"], f"cat{qa['category']}", qa["question"], str(qa["answer"]), texts)
        conv_res=[]
        with ThreadPoolExecutor(max_workers=12) as pool:
            futs={pool.submit(_one,it):it[0] for it in retrieved}
            for f in as_completed(futs):
                try: conv_res.append(f.result())
                except Exception as e: print(f"  [eval err {sid}] {e}",flush=True)
        all_res+=conv_res
        print(f"[{sid}] {len(conv_res)} Q  ({time.time()-t0:.0f}s)",flush=True)

    bycat=defaultdict(list)
    for r in all_res: bycat[r["category"]].append(r["reward"])
    print("\n================ MEM0 per-category (GAAMA protocol) ================")
    print(f"{'cat':<6}{'Mem0':>8}{'n':>6}  (GAAMA same-protocol for reference)")
    gaama_ref={1:72.2,2:71.9,3:49.3,4:87.2}
    for c in (1,2,3,4):
        v=bycat.get(c,[])
        print(f"cat{c:<5}{statistics.mean(v)*100 if v else 0:>8.1f}{len(v):>6}   GAAMA {gaama_ref[c]}")
    allr=[r["reward"] for r in all_res]
    print(f"{'ALL':<6}{statistics.mean(allr)*100:>8.1f}{len(allr):>6}   GAAMA 78.9")
    (_HERE/"data"/"mem0_allcats_results.jsonl").write_text("\n".join(json.dumps(r,ensure_ascii=False) for r in all_res),encoding="utf-8")

if __name__=="__main__":
    main()
