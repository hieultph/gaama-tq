"""Run MAGMA memory+retrieval on LoCoMo-10 under GAAMA's protocol.

Faithful design: MAGMA builds memory and retrieves via QueryEngine.query()
(its shipped retrieval, shipped top_k). We take the ranked retrieved node texts
and hand them to gaama_bridge (GAAMA's exact 1000-word trim + gpt-4o-mini
answerer + fractional judge). MAGMA's own best-of-N answerer / LLM judge /
metrics are NOT used (best-of-N leaks the gold answer at inference).

Validation status: bridge is smoke-tested (see smoke_test_bridge.py). This
runner follows the verified MAGMA API (QueryEngine.query -> anchor_nodes) and is
finalized/validated by the 1-conversation calibration run (needs MAGMA deps:
torch, faiss-cpu, sentence-transformers).

Usage:
  python run_magma_locomo.py --repo-path <MAGMA_dir> --embedding minilm \
      --samples conv-26 --max-questions 0 --out-dir data/results/magma
  # --embedding openai  requires copying shims/magma_openai_encoder.py into
  #   <MAGMA_dir>/memory/openai_encoder.py first (parity variant A).
  # --max-questions 0    means ALL questions.
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from common import gaama_bridge as gb          # noqa: E402
from common import aggregate as agg            # noqa: E402

CATEGORIES = {1, 2, 3, 4}


def _node_text(node) -> str:
    """Ranked-node -> text, INCLUDING the temporal metadata MAGMA attaches to the
    node (conversation date + extracted event dates). MAGMA's own answerer surfaces
    these via format_context_for_qa (`[Conversation: <date>]` + `Event dates
    mentioned: ...`); extracting only raw original_text would strip MAGMA's temporal
    signal and unfairly tank temporal questions. We mirror MAGMA's own formatting so
    each retrieved item carries its dates, exactly as GAAMA's dated episodes do."""
    attrs = getattr(node, "attributes", {}) or {}
    body = (attrs.get("original_text")
            or getattr(node, "content_narrative", None)
            or attrs.get("narrative")
            or str(getattr(node, "content", ""))).strip()
    # conversation date (node.timestamp) — matches answer_formatter.py:927-930
    prefix = ""
    ts = getattr(node, "timestamp", None)
    if ts is not None:
        try:
            prefix = f"[{ts.strftime('%d %B %Y')}] "
        except Exception:
            s = str(ts).strip()
            if s and s.lower() != "none":
                prefix = f"[{s}] "
    # extracted event dates (node.attributes['dates_mentioned']) — matches :936-954
    suffix = ""
    dm = attrs.get("dates_mentioned")
    if dm:
        origs = [d.get("original") for d in dm if isinstance(d, dict) and d.get("original")]
        if origs:
            suffix = f" (event dates: {', '.join(origs)})"
    return f"{prefix}{body}{suffix}".strip()


def _qa_fields(qa):
    q = getattr(qa, "question", None)
    gold = getattr(qa, "final_answer", None)
    if gold is None:
        gold = getattr(qa, "answer", None)
    cat = getattr(qa, "category", None)
    return q, (str(gold) if gold is not None else ""), cat


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-path", required=True, help="Path to cloned MAGMA repo")
    ap.add_argument("--embedding", choices=["minilm", "openai"], default="minilm")
    ap.add_argument("--samples", nargs="*", default=None,
                    help="sample_ids e.g. conv-26; default = all 10")
    ap.add_argument("--max-questions", type=int, default=0, help="0 = all")
    ap.add_argument("--out-dir", default=str(_HERE / "data" / "results" / "magma"))
    ap.add_argument("--cache-dir", default=str(_HERE / "data" / "magma_cache"))
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--top-k", type=int, default=60,
                    help="ranked nodes surfaced from MAGMA's retrieval; the 1000-word "
                         "budget (applied downstream) is the real cap, so this is set "
                         "generously so the budget binds equally across systems.")
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    repo = Path(args.repo_path).resolve()
    sys.path.insert(0, str(repo))
    # MAGMA imports (verified: load_dataset.load_locomo_dataset, memory.*)
    from load_dataset import load_locomo_dataset          # type: ignore
    from memory.memory_builder import MemoryBuilder        # type: ignore
    from memory.query_engine import QueryEngine            # type: ignore

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = repo / "data" / "locomo10.json"         # copy GAAMA's file here first
    samples = load_locomo_dataset(str(dataset_path))
    # MAGMA's loader labels samples by index ("0".."9"); map to GAAMA conv-ids by
    # position from the raw JSON so outputs/filters use the real sample_id.
    import json as _json
    raw_ids = [s["sample_id"] for s in _json.loads(Path(dataset_path).read_text(encoding="utf-8"))]
    wanted = set(args.samples) if args.samples else None

    all_results = []
    for i, sample in enumerate(samples):
        sid = raw_ids[i]
        if wanted and sid not in wanted:
            continue
        t0 = time.time()
        cache = Path(args.cache_dir) / str(sid); cache.mkdir(parents=True, exist_ok=True)
        builder = MemoryBuilder(str(cache), llm_model="gpt-4o-mini",
                                embedding_model=args.embedding)
        if (cache / "graph.json").exists() and not args.rebuild:
            builder.load()
        else:
            builder.build_memory(sample); builder.save()
        qe = QueryEngine(builder.trg, builder.node_index,
                         entity_session_map=None, entity_dia_map=None)

        qa_all = [qa for qa in sample.qa if getattr(qa, "category", None) in CATEGORIES
                  and (getattr(qa, "final_answer", None) or getattr(qa, "answer", None))]
        if args.max_questions:
            qa_all = qa_all[:args.max_questions]

        def _one(idx_qa):
            idx, qa = idx_qa
            q, gold, cat = _qa_fields(qa)
            # MAGMA's shipped top_k (30 multi-hop / 15 else). Its retrieval fan-out
            # caps the fused pool at ~18 items regardless of top_k, so this is run
            # as-shipped; the 1000-word budget is a ceiling (MAGMA stays under it).
            top_k = 30 if cat == 1 else 15
            _ctx, _ = qe.query(q, top_k=top_k)
            ranked = [_node_text(n) for n in getattr(_ctx, "anchor_nodes", [])]
            ranked = [t for t in ranked if t]
            return gb.eval_question(str(sid), idx, cat,
                                    f"cat{cat}", q, gold, ranked)

        conv_results = []
        with ThreadPoolExecutor(max_workers=min(args.workers, len(qa_all) or 1)) as pool:
            futs = {pool.submit(_one, (i, qa)): i for i, qa in enumerate(qa_all)}
            for f in as_completed(futs):
                try:
                    conv_results.append(f.result())
                except Exception as e:  # noqa: BLE001
                    print(f"  [{sid}:{futs[f]}] ERROR: {e}", flush=True)
        agg.write_conversation(conv_results, out_dir, str(sid))
        all_results += conv_results
        r = sum(x["reward"] for x in conv_results) / max(1, len(conv_results))
        print(f"[{sid}] {len(conv_results)} q  reward={r:.4f}  "
              f"({time.time()-t0:.0f}s)", flush=True)

    row = agg.print_report(all_results, "MAGMA")
    agg.save_summary(row, out_dir, "MAGMA")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
