#!/usr/bin/env bash
# Full MAGMA LoCoMo-10 run, parallelized across conversations (construction is
# ~40 min/conv and per-turn sequential within a conv, so we fan out across convs).
# conv-26 is already cached from calibration. Bounded to PAR concurrent builds.
set -u
SCRATCH="${SCRATCH:?set SCRATCH to the dir holding baseline repo checkouts}"
HARNESS="$(cd "$(dirname "$0")" && pwd)"
OUT="$HARNESS/data/results/magma"
CACHE="$HARNESS/data/magma_cache"
LOGDIR="$HARNESS/data/magma_logs"
mkdir -p "$OUT" "$LOGDIR"
CONVS=(conv-26 conv-30 conv-41 conv-42 conv-43 conv-44 conv-47 conv-48 conv-49 conv-50)
PAR=${1:-5}   # concurrent conversations

run_one() {
  local sid="$1"
  cd "$HARNESS" && PYTHONUTF8=1 python run_magma_locomo.py \
    --repo-path "$SCRATCH/MAGMA" --embedding openai --samples "$sid" \
    --out-dir "$OUT" --cache-dir "$CACHE" --workers 12 \
    > "$LOGDIR/$sid.log" 2>&1
  echo "[$sid] done (exit $?)"
}

i=0
for sid in "${CONVS[@]}"; do
  run_one "$sid" &
  i=$((i+1))
  if (( i % PAR == 0 )); then wait; fi
done
wait
echo "=== ALL MAGMA CONVS DONE ==="
ls -1 "$OUT"/conv-*.jsonl 2>/dev/null | wc -l | sed 's/^/jsonl files: /'
