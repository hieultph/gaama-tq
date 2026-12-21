#!/usr/bin/env bash
# Full HyperMem LoCoMo-10 eval. Retrieval is serial WITHIN a process (embedding
# HTTP path not concurrency-safe), so we run 3 processes in parallel, each over a
# disjoint group of conversations; gen+judge is parallel within each process.
set -u
SCRATCH="${SCRATCH:?set SCRATCH to the dir holding baseline repo checkouts}"
HARNESS="$(cd "$(dirname "$0")" && pwd)"
EXP="HyperMem-v3_sum_alpha0.5_RRF_fix-100-15-20-30_r011_wo-rerank_cot"
OUT="$HARNESS/data/results/hypermem"
LOGDIR="$HARNESS/data/hypermem_logs"
mkdir -p "$OUT" "$LOGDIR"

run_group() {
  local name="$1"; shift
  cd "$HARNESS" && PYTHONUTF8=1 PYTHONIOENCODING=utf-8 python run_hypermem_locomo.py \
    --repo-path "$SCRATCH/HyperMem" --exp-name "$EXP" --samples "$@" \
    --out-dir "$OUT" --workers 12 > "$LOGDIR/group_$name.log" 2>&1
  echo "[group $name] done (exit $?)"
}

run_group A conv-26 conv-30 conv-41 conv-42 &
run_group B conv-43 conv-44 conv-47 &
run_group C conv-48 conv-49 conv-50 &
wait
echo "=== ALL HYPERMEM CONVS DONE ==="
ls -1 "$OUT"/conv-*.jsonl 2>/dev/null | wc -l | sed 's/^/jsonl files: /'
