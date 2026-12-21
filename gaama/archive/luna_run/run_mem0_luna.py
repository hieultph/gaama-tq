"""Build + evaluate Mem0 on GPT-5.6 Luna under GAAMA's identical protocol.

Construction: Mem0 with Luna as its extraction LLM (is_reasoning_model=True,
reasoning_effort=none -> Mem0 emits Luna-valid params: no temperature, no
max_tokens). Fresh store dir, never reuses the gpt-4o-mini stores.
Serving: Mem0.search() -> GAAMA's OWN answerer + fractional judge via
common.gaama_bridge (identical to how MAGMA/HyperMem were scored), but with the
eval model pointed at Luna. Only the memory system + the model change.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

_HERE = Path(__file__).resolve().parent
_LOCOMO = _HERE.parent
_REPO = _LOCOMO.parents[2]
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_LOCOMO))
sys.path.insert(0, str(_LOCOMO / "baselines"))

import luna_compat as L                          # noqa: E402 (patches OpenAILLMAdapter for the bridge)
from common import gaama_bridge as gb            # noqa: E402 (GAAMA answerer + fractional judge)
gb.EVAL_MODEL = L.LUNA_MODEL                      # route bridge answer+judge to Luna
from locomo_eval import compute_summary          # noqa: E402 (identical metric aggregation)
from config import SAMPLE_IDS                     # noqa: E402
from mem0 import Memory                           # noqa: E402

DATA = _LOCOMO / "locomo10.json"
STORE_ROOT = _HERE / "data" / "mem0_luna_stores"
OUT = _HERE / "results" / "mem0"
CATS = {1, 2, 3, 4}


def _cfg(store: Path) -> dict:
    return {
        "llm": {"provider": "openai", "config": {
            "model": L.LUNA_MODEL,
            "is_reasoning_model": True,       # -> drop temperature, use Luna reasoning contract
            "reasoning_effort": L.REASONING_EFFORT,
        }},
        "embedder": {"provider": "openai", "config": {"model": "text-embedding-3-small"}},
        "vector_store": {"provider": "chroma", "config": {"collection_name": "mem0_locomo", "path": str(store)}},
    }


def _sessions(conv: dict):
    """Return (idx, turns, date_str) per session — dates included so Mem0 memories
    carry temporal grounding, matching GAAMA's '[date] speaker: text' episodes.
    This is the canonical fair protocol (baselines/eval_mem0_dated.py); the
    date-less build confounds the temporal category."""
    out = []
    for k in conv:
        m = re.match(r"^session_(\d+)$", k)
        if not m:
            continue
        idx = int(m.group(1))
        dt = conv.get(f"session_{idx}_date_time") or conv.get(f"session_{idx}_date") or ""
        out.append((idx, conv[k], dt))
    out.sort(key=lambda x: x[0])
    return out


def build(sid: str, conv: dict) -> Memory:
    store = STORE_ROOT / sid
    m = Memory.from_config(_cfg(store))
    # Reuse if this Luna store already has vectors (resume-safe).
    if any(store.glob("*.sqlite*")):
        try:
            r = m.search("test", filters={"user_id": sid}, limit=1)
            if (r.get("results") if isinstance(r, dict) else r):
                print(f"  [{sid}] reuse existing Luna store", flush=True)
                return m
        except Exception:
            pass
    spk = [conv.get("speaker_a"), conv.get("speaker_b")]
    for _idx, turns, date_str in _sessions(conv):
        msgs = []
        for t in turns:
            txt = t.get("text", "")
            spkr = t.get("speaker", "user")
            if not txt:
                continue
            content = f"[{date_str}] {txt}" if date_str else txt  # DATE prefix (fair/canonical build)
            msgs.append({"role": "user" if spkr == spk[0] else "assistant", "content": content})
        if msgs:
            try:
                m.add(msgs, user_id=sid)
            except Exception as e:  # noqa: BLE001
                print(f"  [add err {sid}]: {type(e).__name__}: {e}", flush=True)
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-ids", nargs="*", default=None)
    ap.add_argument("--max-workers", type=int, default=12)
    args = ap.parse_args()
    sids = args.sample_ids if args.sample_ids else SAMPLE_IDS
    workers = args.max_workers

    STORE_ROOT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    print("=" * 70, flush=True)
    print(f"[luna-mem0] model={L.LUNA_MODEL} reasoning={L.REASONING_EFFORT} samples={sids}", flush=True)
    print("=" * 70, flush=True)

    data = {d["sample_id"]: d for d in json.loads(DATA.read_text(encoding="utf-8"))}
    all_res = []
    for sid in sids:
        item = data[sid]
        conv = item.get("conversation", {})
        t0 = time.time()
        m = build(sid, conv)
        qa_all = [q for q in item.get("qa", []) if q.get("category") in CATS and q.get("answer")]

        # Phase A: serial retrieval (mem0 embedding path is not concurrency-safe)
        retrieved = []
        for idx, qa in enumerate(qa_all):
            try:
                # mem0 2.0.15: the real fan-out param is `top_k` (default 20);
                # `limit=` is silently ignored (falls into **kwargs). Use top_k so
                # Mem0 actually retrieves 50 items and can fill the 1000-word budget.
                r = m.search(qa["question"], filters={"user_id": sid}, top_k=50)
                items = r.get("results") if isinstance(r, dict) else r
                texts = [(it.get("memory") or it.get("text") or "") for it in (items or [])]
                retrieved.append((idx, qa, [t for t in texts if t]))
            except Exception as e:  # noqa: BLE001
                print(f"  [search err {sid}:{idx}] {type(e).__name__}: {e}", flush=True)

        # Phase B: parallel GAAMA answer+judge (Luna)
        def _one(triple):
            idx, qa, texts = triple
            return gb.eval_question(sid, idx, qa["category"], f"cat{qa['category']}", qa["question"], str(qa["answer"]), texts)

        conv_res = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_one, it): it[0] for it in retrieved}
            for f in as_completed(futs):
                try:
                    conv_res.append(f.result())
                except Exception as e:  # noqa: BLE001
                    print(f"  [eval err {sid}] {type(e).__name__}: {e}", flush=True)

        save_path = OUT / f"{sid}_luna.jsonl"
        with save_path.open("w", encoding="utf-8") as fh:
            for r in sorted(conv_res, key=lambda x: x["question_idx"]):
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        all_res += conv_res
        print(f"[{sid}] {len(conv_res)} Q  ({time.time()-t0:.0f}s)", flush=True)

    summary = compute_summary(all_res)
    (OUT / "summary_luna.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT / "usage_luna_answerjudge.json").write_text(json.dumps(L.usage_cost_usd(), indent=2), encoding="utf-8")
    print(f"\n[luna-mem0] answer+judge usage: {L.usage_cost_usd()}", flush=True)
    print(f"[luna-mem0] done overall={summary.get('overall')} N={summary.get('total')}", flush=True)


if __name__ == "__main__":
    main()
