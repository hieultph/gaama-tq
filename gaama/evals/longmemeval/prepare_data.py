"""GAAMA-TQ: LongMemEval dataset statistics and a stratified dev/test split. CPU only, no API calls.

    python prepare_data.py --data longmemeval_s_cleaned.json --out-dir <dir> [--seed 2026 --dev-size 100]

Writes to --out-dir:
  stats.json            per-type counts, haystack size distributions, estimated GAAMA chunks,
                        session reuse across haystacks
  per_question.jsonl    one line per question (type, abstention, sessions, turns, words, chunks)
  split_groups.json     evidence groups (questions that must stay on the same side of the split)
  split_dev.json        stratified dev set (default 100), question_ids + seed + leakage check
  split_test_pool.json  everything not in dev
  split_pilot.json      3 dev questions (multi-session, knowledge-update, temporal-reasoning),
                        each the median-sized one of its type, for cost measurement
                        (or the ids given by --pilot-ids, which are then forced into dev)
Stratum = question_type x abstention, proportional allocation (largest remainder).

Grouped split (v2, 23/12/2026). LongMemEval has sibling questions built on the same evidence:
an abstention variant `X_abs` of `X` (its answer sessions are renamed `answer_..._abs_k` but hold
the same turns), and pairs with adjacent ids (`9a707b81`/`9a707b82`) that ask two questions about
one evidence set. Dev is used to fit C1's question-type policy and thresholds, so a sibling on the
other side is leakage. Questions are linked when (a) their ids agree after removing `_abs`,
(b) their answer session ids agree after removing `_abs`, or (c) their answer (evidence) sessions
share at least --min-shared-turns user/assistant turns of >= 8 words (normalised text).
Filler (non-evidence) sessions are shared across haystacks by construction of LongMemEval and are
not counted as leakage; their overlap between dev and test is reported for information.
Linked questions form groups (union-find); whole groups are assigned to dev or test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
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


_WORD = re.compile(r"\W+")


def _norm_turn(text: str) -> str:
    return _WORD.sub(" ", (text or "").lower()).strip()


def _base_id(qid: str) -> str:
    return qid.replace("_abs", "")


def evidence_groups(data, min_shared_turns=3, min_words=8):
    """Union-find over questions that share evidence. Returns (groups, links)."""
    qids = [it["question_id"] for it in data]
    parent = {q: q for q in qids}

    def find(q):
        while parent[q] != q:
            parent[q] = parent[parent[q]]
            q = parent[q]
        return q

    links = defaultdict(set)  # (a, b) -> reasons

    def link(a, b, why):
        if a == b:
            return
        a, b = sorted((a, b))
        links[(a, b)].add(why)
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    by_base, by_ans, by_turn = defaultdict(list), defaultdict(set), defaultdict(set)
    for it in data:
        q = it["question_id"]
        by_base[_base_id(q)].append(q)
        ans = set(it.get("answer_session_ids") or [])
        for a in ans:
            by_ans[_base_id(a)].add(q)
        for sid, sess in zip(it.get("haystack_session_ids") or [], it["haystack_sessions"]):
            if sid not in ans:
                continue
            for turn in sess:
                t = _norm_turn(turn.get("content", ""))
                if len(t.split()) >= min_words:
                    by_turn[hashlib.sha1(t.encode()).hexdigest()].add(q)
    for qs in by_base.values():
        for q in qs[1:]:
            link(qs[0], q, "same_base_id")
    for qs in by_ans.values():
        qs = sorted(qs)
        for q in qs[1:]:
            link(qs[0], q, "same_answer_session_id")
    shared = Counter()
    for qs in by_turn.values():
        qs = sorted(qs)
        for i, a in enumerate(qs):
            for b in qs[i + 1:]:
                shared[(a, b)] += 1
    for (a, b), n in shared.items():
        if n >= min_shared_turns:
            link(a, b, "shared_evidence_turns")
    groups = defaultdict(list)
    for q in qids:
        groups[find(q)].append(q)
    out_links = [{"a": a, "b": b, "reasons": sorted(r), "shared_evidence_turns": shared.get((a, b), 0)}
                 for (a, b), r in sorted(links.items())]
    return [sorted(g) for _, g in sorted(groups.items())], out_links


def grouped_stratified_sample(items, groups, size, seed, forced=()):
    """Stratified split by whole groups. A group's stratum is the sorted tuple of its members'
    (question_type x abstention) strata, e.g. ('knowledge-update', 'knowledge-update_abs') for a
    question and its abstention twin. Seats are allocated to group strata in proportion to their
    question counts (largest remainder, in whole groups), so dev keeps the population's share of
    sibling groups. Forced ids' groups count against their stratum's quota first; the rest of each
    stratum is filled in seeded random order."""
    qstratum = {it["question_id"]: f"{it['question_type']}{'_abs' if is_abstention(it['question_id']) else ''}"
                for it in items}
    gkey = [tuple(sorted(qstratum[q] for q in g)) for g in groups]
    members = defaultdict(list)
    for gi, k in enumerate(gkey):
        members[k].append(gi)
    total = sum(len(g) for g in groups)
    quota = {k: size * len(v) * len(k) / total for k, v in members.items()}  # in questions
    n_grp = {k: int(quota[k] // len(k)) for k in members}
    seats = lambda: sum(n_grp[k] * len(k) for k in n_grp)
    for k in sorted(members, key=lambda k: (quota[k] - n_grp[k] * len(k), k), reverse=True):
        if seats() + len(k) <= size and n_grp[k] < len(members[k]):
            n_grp[k] += 1
    of = {q: gi for gi, g in enumerate(groups) for q in g}
    rng = random.Random(seed)
    chosen = []
    for k in sorted(members):
        pool = sorted(members[k], key=lambda gi: groups[gi])
        rng.shuffle(pool)
        must = sorted({of[q] for q in forced if gkey[of[q]] == k})
        pick = must + [gi for gi in pool if gi not in must][:max(0, n_grp[k] - len(must))]
        chosen += pick
    dev = sorted(q for gi in chosen for q in groups[gi])
    counts = Counter(qstratum.values())
    target = Counter()
    for k in members:
        for st in k:
            target[st] += quota[k] / len(k)
    realised = Counter(qstratum[q] for q in dev)
    return dev, {k: {"target": round(target[k], 2), "dev": realised.get(k, 0), "total": counts[k]}
                 for k in sorted(counts)}


def leakage_check(links, dev_set):
    cross = [l for l in links if (l["a"] in dev_set) != (l["b"] in dev_set)]
    return {"linked_pairs": len(links), "cross_split_pairs": len(cross), "cross": cross, "ok": not cross}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--dev-size", type=int, default=100)
    ap.add_argument("--min-shared-turns", type=int, default=3)
    ap.add_argument("--pilot-ids", default="",
                    help="comma-separated question ids to keep as the pilot (forced into dev)")
    ap.add_argument("--split", choices=("grouped", "flat"), default="grouped",
                    help="flat = v1 per-question split (leaks sibling questions; kept for reproducibility)")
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

    groups, links = evidence_groups(data, args.min_shared_turns)
    forced = [q for q in args.pilot_ids.split(",") if q]
    if args.split == "grouped":
        dev_ids, alloc = grouped_stratified_sample(data, groups, args.dev_size, args.seed, forced)
    else:
        dev_ids, alloc = stratified_sample(data, args.dev_size, args.seed)
    dev_set = set(dev_ids)
    test_ids = sorted(r["question_id"] for r in rows if r["question_id"] not in dev_set)
    by_id = {r["question_id"]: r for r in rows}
    leak = leakage_check(links, dev_set)
    filler = lambda ids: {sid for it in data if it["question_id"] in ids
                          for sid in (it.get("haystack_session_ids") or [])
                          if sid not in set(it.get("answer_session_ids") or [])}
    fd, ft = filler(dev_set), filler(set(test_ids))
    leak["filler_sessions_shared_dev_test(info, not leakage)"] = {
        "dev": len(fd), "test": len(ft), "shared": len(fd & ft)}
    stats["evidence_groups"] = {"groups": len(groups), "sizes": dict(sorted(Counter(map(len, groups)).items())),
                                "linked_pairs": len(links), "min_shared_turns": args.min_shared_turns}
    stats["split_leakage_check"] = {k: v for k, v in leak.items() if k != "cross"}
    pilot = [q for q in forced if q in dev_set]
    for t in () if forced else ("multi-session", "knowledge-update", "temporal-reasoning"):
        cand = sorted((by_id[q] for q in dev_ids if by_id[q]["question_type"] == t and not by_id[q]["abstention"]),
                      key=lambda r: (r["chunks"], r["question_id"]))
        if cand:
            pilot.append(cand[len(cand) // 2]["question_id"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "per_question.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    write_json_atomic(args.out_dir / "stats.json", stats)
    write_json_atomic(args.out_dir / "split_groups.json", {
        "min_shared_turns": args.min_shared_turns,
        "groups": [g for g in groups if len(g) > 1], "links": links})
    write_json_atomic(args.out_dir / "split_dev.json", {
        "seed": args.seed, "method": args.split, "size": len(dev_ids), "allocation": alloc,
        "leakage_check": leak, "question_ids": dev_ids})
    write_json_atomic(args.out_dir / "split_test_pool.json", {
        "seed": args.seed, "method": args.split, "size": len(test_ids), "question_ids": test_ids})
    write_json_atomic(args.out_dir / "split_pilot.json", {
        "seed": args.seed,
        "rule": ("fixed ids from --pilot-ids (forced into dev)" if forced
                 else "median-chunk question of each type in dev (non-abstention)"),
        "question_ids": pilot, "chunks": [by_id[q]["chunks"] for q in pilot]})

    print(json.dumps({k: stats[k] for k in ("n_questions", "by_type", "abstention",
                                           "gaama_chunks_per_question", "unique_session_contents",
                                           "session_slots_total")}, indent=2))
    print(f"dev={len(dev_ids)} test_pool={len(test_ids)} pilot={pilot}")
    print("leakage:", json.dumps(stats["split_leakage_check"]), "groups:", json.dumps(stats["evidence_groups"]))
    if args.split == "grouped" and not leak["ok"]:
        raise SystemExit("grouped split still has cross-split links")
    if forced and len(pilot) != len(forced):
        raise SystemExit(f"pilot ids missing from data/dev: {sorted(set(forced) - set(pilot))}")
    print(f"written to {args.out_dir}")


if __name__ == "__main__":
    main()
