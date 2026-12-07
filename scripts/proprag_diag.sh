#!/usr/bin/env bash
# Where did PropRAG spend its time? Progress bars, retry warnings, current state.
cd "$(dirname "$0")/.."
date
for DS in ours_2wiki ours_musique; do
  L=runs/proprag_${DS}.log; [ -f $L ] || continue
  echo "===== $DS ($(stat -c %s $L) bytes)"
  tr '\r' '\n' < $L | grep -oE '^[A-Za-z][A-Za-z ]{3,40}:\s+[0-9]+%\|[^|]*\| *[0-9]+/[0-9]+ \[[^]]*\]' | awk -F: '{last[$1]=$0} END {for (k in last) print last[k]}'
  echo "retry warnings: $(grep -c 'Try again' $L)"
  grep -E 'WARNING|ERROR' $L | cut -c1-140 | sort | uniq -c | sort -rn | head -n 6
done
tail -n 3 runs/queue.log
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
