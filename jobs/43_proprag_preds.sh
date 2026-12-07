#!/usr/bin/env bash
# PropRAG ours_2wiki started before main.py was patched to dump predictions; rerun any ours_* set whose
# log lacks the PRED_DUMP line (OpenIE/LLM caches make this cheap), then copy predictions into runs/.
cd "$(dirname "$0")/.."
for DS in ours_2wiki ours_musique ours_hotpotqa; do
  grep -q PRED_DUMP runs/proprag_${DS}.log 2>/dev/null || { rm -f runs/proprag_${DS}.done; bash run_proprag.sh $DS; }
  P=$(grep -o 'PRED_DUMP [^ ]*' runs/proprag_${DS}.log | tail -n 1 | cut -d' ' -f2)
  case "$P" in /*|"") ;; *) P=~/baselines/PropRAG/$P ;; esac
  [ -n "$P" ] && cp "$P" runs/proprag_${DS}_pred.jsonl && echo "[proprag preds] $DS -> runs/proprag_${DS}_pred.jsonl"
  grep -h PRED_DUMP runs/proprag_${DS}.log | tail -n 1
done
