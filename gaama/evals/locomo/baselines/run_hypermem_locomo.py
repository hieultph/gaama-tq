"""Run HyperMem hypergraph memory+retrieval on LoCoMo-10 under GAAMA's protocol.

Faithful design: HyperMem builds its hypergraph + BM25/dense indices (stages
1-3, shipped code, gpt-4o-mini + text-embedding-3-small via the parity shim),
then its coarse-to-fine retrieval (`hierarchical_retrieval`, stage 4 core) is
called per question to get the RANKED retrieved episodes+facts. Those item texts
go to gaama_bridge (GAAMA's 1000-word trim + gpt-4o-mini answerer + fractional
judge). HyperMem's stage-5 answerer and stage-6 LLM judge are NOT used.

Prerequisites (validated at the 1-conversation calibration run):
  1. Copy GAAMA's locomo10.json to <HyperMem>/data/locomo10.json.
  2. Apply shims/hypermem_embed_patch.md (OpenAI embeddings + gpt-4o-mini).
  3. Build indices: `python hypermem/main/eval.py --stages 1 2 3`
     (or this runner's --build, which shells out to it).
Then this runner consumes the per-conversation hypergraph + indices and calls
`hierarchical_retrieval` directly for each QA.

Kept HyperMem defaults: rerank_type="fix", use_reranker=False,
hypergraph_retrieval_output_type="011" (episodes+facts).
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from common import gaama_bridge as gb          # noqa: E402
from common import aggregate as agg            # noqa: E402

CATEGORIES = {1, 2, 3, 4}


def _item_text(item: dict) -> str:
    """Extract the retrieved item's text from a HyperMem item-data dict, including
    its temporal metadata (facts carry a `temporal` field) so temporal signal is
    preserved symmetrically with the other systems' dated items."""
    base = None
    for k in ("content", "text", "summary", "data", "description"):
        v = item.get(k)
        if isinstance(v, str) and v.strip():
            base = v.strip(); break
        if isinstance(v, dict):
            for kk in ("content", "text", "summary"):
                if isinstance(v.get(kk), str) and v[kk].strip():
                    base = v[kk].strip(); break
        if base:
            break
    if base is None:
        return json.dumps(item)[:500]
    temporal = item.get("temporal")
    if temporal and isinstance(temporal, str) and temporal.lower() not in base.lower():
        base = f"{base} (time: {temporal})"
    return base


def _ranked_texts(retr: dict) -> list[str]:
    """Merge episodes+facts (output_type 011), rank-preserving by score desc."""
    merged = []
    for kind in ("episodes", "facts"):          # topics excluded per '011'
        for item, score in retr.get(kind, []):
            merged.append((float(score), _item_text(item)))
    merged.sort(key=lambda x: -x[0])
    seen, out = set(), []
    for _, t in merged:
        if t and t not in seen:
            seen.add(t); out.append(t)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-path", required=True, help="Path to cloned HyperMem repo")
    ap.add_argument("--exp-name", required=True,
                    help="results/<exp_name>/ dir produced by stages 1-3")
    ap.add_argument("--samples", nargs="*", default=None)
    ap.add_argument("--max-questions", type=int, default=0)
    ap.add_argument("--out-dir", default=str(_HERE / "data" / "results" / "hypermem"))
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    repo = Path(args.repo_path).resolve()
    sys.path.insert(0, str(repo))
    # HyperMem imports (verified seam): stage4 retrieval + config + embedding provider
    from hypermem.config import ExperimentConfig                       # type: ignore
    from hypermem.main import stage4_hypergraph_retrieval as s4         # type: ignore
    from hypermem.llm.embedding_provider import EmbeddingProvider      # type: ignore

    cfg = ExperimentConfig  # class-level attrs; config.py already set to parity values
    # parity: query embedder MUST equal the one used to build stage-3 indices.
    # NOTE: EmbeddingProvider's HTTP path is not concurrency-safe (urllib3 connection
    # reuse race -> AssertionError), so retrieval is run SERIALLY (it is fast); only
    # the downstream gen+judge is parallelized (OpenAI SDK client is thread-safe).
    emb = EmbeddingProvider(
        base_url=cfg.embedding_config["base_url"],
        model_name=cfg.embedding_config["model_name"],
    )

    results_root = repo / "results" / args.exp_name
    hg_dir = results_root / "hypergraphs"
    idx_dir = results_root                       # bm25_index/ and vectors/ live under here
    dataset = json.loads((repo / "data" / "locomo10.json").read_text(encoding="utf-8"))

    from concurrent.futures import ThreadPoolExecutor, as_completed
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    all_results = []
    for i, conv in enumerate(dataset):
        sid = conv.get("sample_id", f"conv-{i}")
        if args.samples and sid not in args.samples:
            continue
        t0 = time.time()
        hg = json.loads((hg_dir / f"hypergraph_conv_{i}.json").read_text(encoding="utf-8"))
        with open(idx_dir / "bm25_index" / f"hypergraph_bm25_index_conv_{i}.pkl", "rb") as f:
            bm = pickle.load(f)
        with open(idx_dir / "vectors" / f"hypergraph_embedding_index_conv_{i}.pkl", "rb") as f:
            emb_index = pickle.load(f)
        spk_a, spk_b = conv["conversation"].get("speaker_a", "A"), conv["conversation"].get("speaker_b", "B")

        qa_all = [q for q in conv.get("qa", [])
                  if q.get("category") in CATEGORIES and q.get("answer")]
        if args.max_questions:
            qa_all = qa_all[:args.max_questions]

        # Phase A: SERIAL retrieval (embedding HTTP path not concurrency-safe).
        retrieved = []
        for j, qa in enumerate(qa_all):
            try:
                retr = s4.hierarchical_retrieval(
                    qa["question"], hg, bm.get("bm25"), bm.get("docs"),
                    emb_index, emb, None, cfg)         # reranker off by default
                retrieved.append((j, qa, _ranked_texts(retr)))
            except Exception as e:  # noqa: BLE001
                print(f"  [{sid}:{j}] RETRIEVAL ERROR: {type(e).__name__}: {e}", flush=True)

        # Phase B: PARALLEL generation + judge (GAAMA bridge; thread-safe).
        def _one(item):
            j, qa, ranked = item
            return gb.eval_question(sid, j, qa["category"], f"cat{qa['category']}",
                                    qa["question"], str(qa["answer"]), ranked)

        conv_results = []
        with ThreadPoolExecutor(max_workers=min(args.workers, len(retrieved) or 1)) as pool:
            futs = {pool.submit(_one, it): it[0] for it in retrieved}
            for fut in as_completed(futs):
                try:
                    conv_results.append(fut.result())
                except Exception as e:  # noqa: BLE001
                    print(f"  [{sid}:{futs[fut]}] EVAL ERROR: {type(e).__name__}: {e}", flush=True)
        agg.write_conversation(conv_results, out_dir, sid)
        all_results += conv_results
        r = sum(x["reward"] for x in conv_results) / max(1, len(conv_results))
        print(f"[{sid}] {len(conv_results)} q  reward={r:.4f}  ({time.time()-t0:.0f}s)", flush=True)

    row = agg.print_report(all_results, "HyperMem")
    agg.save_summary(row, out_dir, "HyperMem")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
