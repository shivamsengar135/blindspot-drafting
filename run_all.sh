#!/usr/bin/env bash
# Full experiment: index + evaluate all methods on the three benchmarks (1000 questions each).
# Waits for the GPU to be free of the user's own jobs before each dataset. Resumable: finished
# indexes are reused, and datasets with an existing summary.json are skipped.
# Usage (inside WSL): bash run_all.sh [n=1000] [methods=all]
set -uo pipefail
cd "$(dirname "$0")"
N=${1:-1000}; METHODS=${2:-all}; CONFIG=${3:-configs/tuned_2wiki.json}
mkdir -p runs
wait_gpu() {
  local streak=0 used
  while [ $streak -lt 2 ]; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    if pgrep -f "venvs/halluc/bin/python" >/dev/null || [ "$used" -gt 4000 ]; then streak=0; else streak=$((streak + 1)); fi
    [ $streak -lt 2 ] && sleep 60
  done
}
for DS in 2wiki musique hotpotqa; do
  if [ -f "runs/results/${DS}_${N}/summary.json" ]; then echo "[skip] $DS done"; continue; fi
  wait_gpu
  echo "[start] $DS n=$N  $(date)"
  bash run.sh "$DS" "$N" "$METHODS" 0 --config "$CONFIG" > "runs/full_${DS}_${N}.log" 2>&1
  tr '\r' '\n' < "runs/full_${DS}_${N}.log" | grep -E 'answer recall' | tail -1
  tr '\r' '\n' < "runs/full_${DS}_${N}.log" | grep -A12 '^method ' || echo "[FAIL] $DS - see runs/full_${DS}_${N}.log"
  echo "[done] $DS  $(date)"
done
