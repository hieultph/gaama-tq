"""GAAMA-TQ: LongMemEval dataset statistics and a stratified dev/test split. CPU only, no API calls.

    python prepare_data.py --data longmemeval_s_cleaned.json --out-dir <dir> [--seed 2026 --dev-size 100]

Writes to --out-dir:
  stats.json            per-type counts, haystack size distributions, estimated GAAMA chunks,
                        session reuse across haystacks
  per_question.jsonl    one line per question (type, abstention, sessions, turns, words, chunks)
  split_dev.json        stratified dev set (default 100), question_ids + seed
  split_test_pool.json  everything not in dev
  split_pilot.json      3 dev questions (multi-session, knowledge-update, temporal-reasoning),
                        each the median-sized one of its type, for cost measurement
Stratum = question_type x abstention, proportional allocation (largest remainder).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from lme_common import (
    MAX_TOKENS_PER_CHUNK, estimate_chunks, haystack_to_events, is_abstention, load_dataset,
    write_json_atomic,
)


def _dist(xs):
    xs = sorted(xs)
    q = lambda p: xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))]
    return {"n": len(xs), "mean": round(statistics.fmean(xs), 1), "min": xs[0], "p25": q(0.25),
            "median": q(0.5), "p75": q(0.75), "p95": q(0.95), "max": xs[-1], "sum": sum(xs)}


def stratified_sample(items, size, seed):
    strata = defaultdict(list)
    for it in items:
        strata[(it["question_type"], is_abstention(it["question_id"]))].append(it["question_id"])
    total = sum(len(v) for v in strata.values())
    quotas = {k: size * len(v) / total for k, v in strata.items()}
    alloc = {k: int(q) for k, q in quotas.items()}
    rest = size - sum(alloc.values())
    for k in sorted(quotas, key=lambda k: (quotas[k] - alloc[k], str(k)), reverse=True)[:rest]:
        alloc[k] += 1
    rng = random.Random(seed)
    chosen = []
    for k in sorted(strata, key=str):
        ids = sorted(strata[k])
        rng.shuffle(ids)
        chosen += ids[:alloc[k]]
    return sorted(chosen), {f"{k[0]}{'_abs' if k[1] else ''}": v for k, v in sorted(alloc.items(), key=str)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--dev-size", type=int, default=100)
    args = ap.parse_args()

    data = load_dataset(args.data)
    rows, sess_ids, sess_hash = [], Counter(), Counter()
    for it in data:
        ev = haystack_to_events(it)
        words = sum(len(e.content.split()) for e in ev)
        rows.append({
            "question_id": it["question_id"], "question_type": it["question_type"],
            "abstention": is_abstention(it["question_id"]),
            "sessions": len(it["haystack_sessions"]), "turns": len(ev), "words": words,
            "chunks": estimate_chunks(ev, MAX_TOKENS_PER_CHUNK),
            "answer_sessions": len(it.get("answer_session_ids") or []),
            "question_date": it.get("question_date", ""),
        })
        for sid, sess in zip(it.get("haystack_session_ids") or [], it["haystack_sessions"]):
            sess_ids[sid] += 1
            sess_hash[hashlib.sha1(json.dumps(sess, sort_keys=True).encode()).hexdigest()] += 1

    by_type = Counter(r["question_type"] for r in rows)
    stats = {
        "data_file": str(args.data), "n_questions": len(rows),
        "by_type": dict(sorted(by_type.items())),
        "abstention": sum(r["abstention"] for r in rows),
        "sessions_per_question": _dist([r["sessions"] for r in rows]),
        "turns_per_question": _dist([r["turns"] for r in rows]),
        "words_per_question": _dist([r["words"] for r in rows]),
        "gaama_chunks_per_question": _dist([r["chunks"] for r in rows]),
        "max_tokens_per_chunk(words)": MAX_TOKENS_PER_CHUNK,
        "session_slots_total": sum(sess_ids.values()),
        "unique_session_ids": len(sess_ids),
        "unique_session_contents": len(sess_hash),
        "note": "chunks replicate GAAMA's word-count chunker; build cost scales with chunks",
    }
    by_type_chunks = defaultdict(list)
    for r in rows:
        by_type_chunks[r["question_type"]].append(r["chunks"])
    stats["chunks_by_type"] = {t: _dist(v) for t, v in sorted(by_type_chunks.items())}

    dev_ids, alloc = stratified_sample(data, args.dev_size, args.seed)
    dev_set = set(dev_ids)
    test_ids = sorted(r["question_id"] for r in rows if r["question_id"] not in dev_set)
    by_id = {r["question_id"]: r for r in rows}
    pilot = []
    for t in ("multi-session", "knowledge-update", "temporal-reasoning"):
        cand = sorted((by_id[q] for q in dev_ids if by_id[q]["question_type"] == t and not by_id[q]["abstention"]),
                      key=lambda r: (r["chunks"], r["question_id"]))
        if cand:
            pilot.append(cand[len(cand) // 2]["question_id"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "per_question.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    write_json_atomic(args.out_dir / "stats.json", stats)
    write_json_atomic(args.out_dir / "split_dev.json", {
        "seed": args.seed, "size": len(dev_ids), "allocation": alloc, "question_ids": dev_ids})
    write_json_atomic(args.out_dir / "split_test_pool.json", {
        "seed": args.seed, "size": len(test_ids), "question_ids": test_ids})
    write_json_atomic(args.out_dir / "split_pilot.json", {
        "seed": args.seed, "rule": "median-chunk question of each type in dev (non-abstention)",
        "question_ids": pilot, "chunks": [by_id[q]["chunks"] for q in pilot]})

    print(json.dumps({k: stats[k] for k in ("n_questions", "by_type", "abstention",
                                           "gaama_chunks_per_question", "unique_session_contents",
                                           "session_slots_total")}, indent=2))
    print(f"dev={len(dev_ids)} test_pool={len(test_ids)} pilot={pilot}")
    print(f"written to {args.out_dir}")


if __name__ == "__main__":
    main()
