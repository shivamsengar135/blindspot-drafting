#!/usr/bin/env bash
# PropRAG rerun progress (job 43).
cd "$(dirname "$0")/.."
date; tail -n 2 runs/queue.log
grep -E 'start|exit' runs/jobs/43_proprag_preds.log
for d in ours_2wiki ours_musique ours_hotpotqa; do
  L=runs/proprag_$d.log; [ -f $L ] || continue
  echo "== $d"; tr '\r' '\n' < $L | grep -E '^[A-Za-z ]+:\s+[0-9]+%' | awk -F: '{last[$1]=$0} END {for (k in last) print last[k]}' | cut -c1-170
  echo "giveups: $(grep -c PROPRAG_GIVEUP $L)"; grep PRED_DUMP $L | cut -c1-250
done
