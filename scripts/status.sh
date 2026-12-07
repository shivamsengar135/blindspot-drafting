#!/usr/bin/env bash
# Read-only progress snapshot of the queue and the current job.
cd "$(dirname "$0")/.."
date
tail -n 4 runs/queue.log
echo "== job 41 log"; grep -vE '^\s*$' runs/jobs/41_readers2.log | tail -n 8 | cut -c1-200
for t in olmo3_7b qwen25_14b; do
  echo "== $t outputs"; ls runs/rd_$t/results 2>/dev/null | tr '\n' ' '; echo
  ls runs/rd_$t/results_distilled 2>/dev/null | tr '\n' ' '; echo
done
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
