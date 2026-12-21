"""Fair re-run: build Mem0 memory WITH session dates in each message (matching
GAAMA's '[date] speaker: text' episode format), then evaluate all categories
under GAAMA's protocol. Removes the temporal confound from the date-less build.
"""
from __future__ import annotations
import json, re, statistics, sys, time
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[3]
sys.path.insert(0, str(_HERE))
from common import gaama_bridge as gb

DATA = _REPO / "evals" / "locomo" / "locomo10.json"
STORE_ROOT = _HERE / "data" / "mem0_dated_stores"
SAMPLE_IDS = ["conv-26","conv-30","conv-41","conv-42","conv-43","conv-44","conv-47","conv-48","conv-49","conv-50"]
CATS = {1,2,3,4}
from mem0 import Memory

def _cfg(store):
    return {"llm":{"provider":"openai","config":{"model":"gpt-4o-mini","temperature":0}},
            "embedder":{"provider":"openai","config":{"model":"text-embedding-3-small"}},
            "vector_store":{"provider":"chroma","config":{"collection_name":"mem0_locomo","path":str(store)}}}

def _sessions(conv):
    out=[]
    for k in conv:
        m=re.match(r"^session_(\d+)$",k)
        if not m: continue
        idx=int(m.group(1))
        dt=conv.get(f"session_{idx}_date_time") or conv.get(f"session_{idx}_date") or ""
        out.append((idx, conv[k], dt))
    out.sort(key=lambda x:x[0]); return out

def build(sid, conv):
    store=STORE_ROOT/sid
    m=Memory.from_config(_cfg(store))
    # reuse if already built (has memories)
    try:
        r=m.search("test", filters={"user_id":sid}, limit=1)
        if (r.get("results") if isinstance(r,dict) else r): return m
    except Exception: pass
    spk=[conv.get("speaker_a"),conv.get("speaker_b")]
    for _idx,turns,date_str in _sessions(conv):
        msgs=[]
        for t in turns:
            txt=t.get("text",""); spkr=t.get("speaker","user")
            if not txt: continue
            content=f"[{date_str}] {txt}" if date_str else txt   # DATE prefix (the fix)
            msgs.append({"role":"user" if spkr==spk[0] else "assistant","content":content})
        if msgs:
            try: m.add(msgs, user_id=sid)
            except Exception as e: print(f"  [add err {sid}] {e}",flush=True)
    return m

def main():
    STORE_ROOT.mkdir(parents=True, exist_ok=True)
    data={d["sample_id"]:d for d in json.loads(DATA.read_text(encoding="utf-8"))}
    all_res=[]
    for sid in SAMPLE_IDS:
        conv=data[sid].get("conversation",{})
        t0=time.time(); m=build(sid, conv)
        qa_all=[q for q in data[sid].get("qa",[]) if q.get("category") in CATS and q.get("answer")]
        retrieved=[]
        for idx,qa in enumerate(qa_all):
            try:
                r=m.search(qa["question"], filters={"user_id":sid}, limit=50)
                items=r.get("results") if isinstance(r,dict) else r
                texts=[(it.get("memory") or it.get("text") or "") for it in (items or [])]
                retrieved.append((idx,qa,[t for t in texts if t]))
            except Exception as e: print(f"  [search err {sid}:{idx}] {e}",flush=True)
        def _one(item):
            idx,qa,texts=item
            return gb.eval_question(sid, idx, qa["category"], f"cat{qa['category']}", qa["question"], str(qa["answer"]), texts)
        with ThreadPoolExecutor(max_workers=12) as pool:
            futs={pool.submit(_one,it):it[0] for it in retrieved}
            for f in as_completed(futs):
                try: all_res.append(f.result())
                except Exception as e: print(f"  [eval err {sid}] {e}",flush=True)
        print(f"[{sid}] {len(retrieved)} Q built+eval ({time.time()-t0:.0f}s)",flush=True)

    bycat=defaultdict(list)
    for r in all_res: bycat[r["category"]].append(r["reward"])
    print("\n========= MEM0 with dates — per-category (GAAMA protocol) =========")
    gaama={1:72.2,2:71.9,3:49.3,4:87.2}; nodate={1:62.6,2:14.7,3:35.8,4:72.4}
    print(f"{'cat':<6}{'Mem0+date':>10}{'Mem0 no-date':>13}{'GAAMA':>8}{'n':>6}")
    for c in (1,2,3,4):
        v=bycat.get(c,[])
        print(f"cat{c:<5}{(statistics.mean(v)*100 if v else 0):>10.1f}{nodate[c]:>13}{gaama[c]:>8}{len(v):>6}")
    allr=[r["reward"] for r in all_res]
    print(f"{'ALL':<6}{statistics.mean(allr)*100:>10.1f}{'56.3':>13}{'78.9':>8}{len(allr):>6}")
    (_HERE/"data"/"mem0_dated_results.jsonl").write_text("\n".join(json.dumps(r,ensure_ascii=False) for r in all_res),encoding="utf-8")

if __name__=="__main__":
    main()
