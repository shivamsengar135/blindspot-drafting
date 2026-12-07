#!/usr/bin/env bash
# Wait until the user's own GPU jobs (anything running from ~/venvs/halluc) are gone and
# GPU memory is free for 3 consecutive checks, then run the pipeline.
# Usage: bash wait_then_run.sh <dataset> <n> [methods]
free_streak=0
while [ $free_streak -lt 3 ]; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  if pgrep -f "venvs/halluc/bin/python" >/dev/null || [ "$used" -gt 4000 ]; then
    free_streak=0
  else
    free_streak=$((free_streak + 1))
  fi
  sleep 60
done
echo "GPU free at $(date) (${used} MiB in use)"
cd "$(dirname "$0")" && mkdir -p runs
bash run.sh "$@"
