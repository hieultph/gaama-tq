"""Run Mem0 on Cat3 (inference) under GAAMA's identical protocol and diagnose.

Mem0 builds memory per conversation (base vector-store config, gpt-4o-mini +
text-embedding-3-small), retrieves for each Cat3 question, and the retrieved
memories go through GAAMA's OWN answerer + fractional judge (common.gaama_bridge),
exactly as MAGMA/HyperMem were scored. Then we compare per-question to GAAMA and
diagnose retrieval-miss vs abstention.
"""
from __future__ import annotations
import json, re, statistics, sys, time
from pathlib import Path
from collections import Counter

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[3]
sys.path.insert(0, str(_HERE))
from common import gaama_bridge as gb   # GAAMA answerer + fractional judge

DATA = _REPO / "evals" / "locomo" / "locomo10.json"
STORE_ROOT = _HERE / "data" / "mem0_cat3_stores"
SAMPLE_IDS = ["conv-26","conv-30","conv-41","conv-42","conv-43","conv-44","conv-47","conv-48","conv-49","conv-50"]

from mem0 import Memory

def _cfg(store):
    return {"llm": {"provider":"openai","config":{"model":"gpt-4o-mini","temperature":0}},
            "embedder": {"provider":"openai","config":{"model":"text-embedding-3-small"}},
            "vector_store": {"provider":"chroma","config":{"collection_name":"mem0_locomo","path":str(store)}}}

def _sessions(conv):
    out=[]
    for k in sorted(conv.keys()):
        m=re.match(r"^session_(\d+)$",k)
        if m: out.append((int(m.group(1)), conv[k]))
    out.sort(key=lambda x:x[0]); return out

def build(sid, conv):
    store = STORE_ROOT / sid
    m = Memory.from_config(_cfg(store))
    if (store / "chroma.sqlite3").exists() or any(store.glob("*.sqlite*")):
        # already built (has vectors) -> reuse
        try:
            r=m.search("test", filters={"user_id":sid}, limit=1)
            if (r.get("results") if isinstance(r,dict) else r): return m
        except Exception: pass
    spk=[conv.get("speaker_a"),conv.get("speaker_b")]
    for _idx,turns in _sessions(conv):
        msgs=[]
        for t in turns:
            txt=t.get("text",""); spkr=t.get("speaker","user")
            if not txt: continue
            msgs.append({"role":"user" if spkr==spk[0] else "assistant","content":txt})
        if msgs:
            try: m.add(msgs, user_id=sid)
            except Exception as e: print(f"  [add err {sid}]:{e}",flush=True)
    return m

def main():
    STORE_ROOT.mkdir(parents=True, exist_ok=True)
    data={d["sample_id"]:d for d in json.loads(DATA.read_text(encoding="utf-8"))}
    all_res=[]
    for sid in SAMPLE_IDS:
        item=data[sid]; conv=item.get("conversation",{})
        t0=time.time(); m=build(sid, conv)
        cat3=[q for q in item.get("qa",[]) if q.get("category")==3 and q.get("answer")]
        for idx,qa in enumerate(cat3):
            q=qa["question"]; gold=str(qa["answer"])
            try:
                r=m.search(q, filters={"user_id":sid}, limit=50)
                items=r.get("results") if isinstance(r,dict) else r
                texts=[(it.get("memory") or it.get("text") or "") for it in (items or [])]
                texts=[t for t in texts if t]
            except Exception as e:
                print(f"  [search err {sid}:{idx}]:{e}",flush=True); texts=[]
            res=gb.eval_question(sid, idx, 3, "cat3", q, gold, texts)
            res["retrieved_texts_n"]=len(texts)
            all_res.append(res)
        print(f"[{sid}] {len(cat3)} cat3 Q  ({time.time()-t0:.0f}s)",flush=True)

    # report + diagnose
    rew=[r["reward"] for r in all_res]
    print("\n================ MEM0 Cat3 (GAAMA protocol) ================")
    print(f"Mem0 Cat3 mean reward: {statistics.mean(rew)*100:.1f}  (n={len(rew)})")
    print(f"reward dist: {dict(Counter(round(r,1) for r in rew))}")
    print("GAAMA Cat3 (same protocol, archived): 49.3")
    # failure diagnosis
    STOP=set('the a an of to in on at for and or is are was were be been being with as by that this it he she they his her their would might likely could'.split())
    def kt(s): return [w for w in re.findall(r'[a-z0-9]+',(s or '').lower()) if w not in STOP and len(w)>2]
    ABST=('not provide','not explicit','cannot','no information','no explicit','unclear','not mention','not specif','does not','not stated','not enough','not determine','no direct')
    fails=[r for r in all_res if r["reward"]<0.5]
    miss=sum(1 for r in fails if sum(1 for w in kt(str(r.get('answer',''))) if w in (r.get('retrieved_memory','') or '').lower())/max(1,len(kt(str(r.get('answer',''))))) <0.5)
    abst=sum(1 for r in fails if any(a in (r.get('hypothesis','') or '').lower() for a in ABST))
    print(f"failures(r<0.5): {len(fails)}  | gold-not-in-retrieved {miss} ({miss/max(1,len(fails))*100:.0f}%) | abstains {abst} ({abst/max(1,len(fails))*100:.0f}%)")
    (_HERE/"data"/"mem0_cat3_results.jsonl").write_text("\n".join(json.dumps(r,ensure_ascii=False) for r in all_res),encoding="utf-8")

if __name__=="__main__":
    main()
