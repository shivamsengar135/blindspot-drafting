#!/usr/bin/env bash
# Retrieval-recall sweep over chain_search hop cost on the dev set (naive method only = cheap).
cd "$(dirname "$0")/.."
for hc in 0.2 0.3 0.4; do
  bash run.sh 2wiki 300 naive 1000 --hop-cost "$hc" --out "runs/results/recall_hc$hc" > "runs/recall_hc$hc.log" 2>&1
  echo "hop_cost=$hc $(grep -E 'answer recall|Error:' "runs/recall_hc$hc.log" | tail -1)"
done
