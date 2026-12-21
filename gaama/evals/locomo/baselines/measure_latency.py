"""Measure per-query RETRIEVAL latency (the retrieval seam only, no gen/judge).

  python measure_latency.py --system hypermem --repo <HyperMem> --exp <name> [--n 30]
  python measure_latency.py --system magma    --repo <MAGMA>    [--n 30]

Reports mean / median / p95 wall-clock per query over conv-26 questions, after a
few warmup calls. Both systems embed the query with OpenAI text-embedding-3-small,
so latency includes that API round-trip (a network cost, same for all systems),
plus each system's own compute (MAGMA: faiss + graph traversal + rerank;
HyperMem: BM25 + dense + RRF over 3 layers).
"""
from __future__ import annotations
import argparse, json, pickle, statistics, sys, time
from pathlib import Path


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def report(name, times_ms):
    print(f"\n{name} retrieval latency per query (n={len(times_ms)}):")
    print(f"  mean   = {statistics.mean(times_ms):7.1f} ms")
    print(f"  median = {statistics.median(times_ms):7.1f} ms")
    print(f"  p95    = {pct(times_ms, 0.95):7.1f} ms")
    print(f"  min/max= {min(times_ms):.1f} / {max(times_ms):.1f} ms")


def questions(n):
    data = json.loads(Path("data/locomo10.json").read_text(encoding="utf-8"))
    qs = [q["question"] for q in data[0]["qa"] if q.get("category") in (1, 2, 3, 4) and q.get("answer")]
    return qs[: n + 3]  # +3 warmup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["magma", "hypermem"], required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--exp", default=None)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--n", type=int, default=30)
    args = ap.parse_args()
    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(repo))
    qs = questions(args.n)

    if args.system == "magma":
        from memory.memory_builder import MemoryBuilder
        from memory.query_engine import QueryEngine
        b = MemoryBuilder(args.cache, llm_model="gpt-4o-mini", embedding_model="openai"); b.load()
        qe = QueryEngine(b.trg, b.node_index, entity_session_map=None, entity_dia_map=None)
        def one(q): qe.query(q, top_k=15)
    else:
        from hypermem.config import ExperimentConfig as C
        from hypermem.main import stage4_hypergraph_retrieval as s4
        from hypermem.llm.embedding_provider import EmbeddingProvider
        R = repo / "results" / args.exp
        hg = json.loads((R / "hypergraphs/hypergraph_conv_0.json").read_text(encoding="utf-8"))
        bm = pickle.load(open(R / "bm25_index/hypergraph_bm25_index_conv_0.pkl", "rb"))
        ei = pickle.load(open(R / "vectors/hypergraph_embedding_index_conv_0.pkl", "rb"))
        emb = EmbeddingProvider(base_url=C.embedding_config["base_url"], model_name=C.embedding_config["model_name"])
        def one(q): s4.hierarchical_retrieval(q, hg, bm.get("bm25"), bm.get("docs"), ei, emb, None, C)

    for q in qs[:3]:          # warmup
        one(q)
    times = []
    for q in qs[3:]:
        t0 = time.perf_counter(); one(q); times.append((time.perf_counter() - t0) * 1000)
    report(args.system.upper(), times)


if __name__ == "__main__":
    main()
