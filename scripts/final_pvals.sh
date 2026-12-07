#!/usr/bin/env bash
# Recompute every reader's test table with the order-independent bootstrap (gate_explore.boot seed=0 per call).
cd "$(dirname "$0")/.."
PY=~/venvs/specpath/bin/python
OUT=runs/final_pvals.txt
: > $OUT
for pair in "Qwen2.5-7B:runs/results:" "Qwen2.5-7B-comp:runs/results:_comp" "Mistral-7B:runs/r2/results:" "Mistral-7B-comp:runs/r2/results:_comp" \
            "Falcon3-7B:runs/rd_falcon3_7b/results:" "Granite-4.2-8B:runs/rd_granite42_8b_long/results:" "Granite-4.2-8B-xfam:runs/rd_granite42_8b_long/results:_xfam" \
            "OLMo-3-7B:runs/rd_olmo3_7b/results:" "Qwen2.5-14B:runs/rd_qwen25_14b/results:"; do
  IFS=: read -r NAME RES TAG <<< "$pair"
  [ -f "$RES/2wiki_1000/choose$TAG.jsonl" ] || { echo "## $NAME: missing choose$TAG" >> $OUT; continue; }
  echo "## $NAME (tag '${TAG}')" >> $OUT
  RES=$RES $PY -m scripts.gate_explore "$TAG" >> $OUT 2>&1
done
echo "## baselines std" >> $OUT; $PY -m scripts.compare_baselines '' >> $OUT 2>&1
echo "## baselines comp" >> $OUT; $PY -m scripts.compare_baselines _comp >> $OUT 2>&1
echo done
