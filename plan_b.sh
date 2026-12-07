#!/usr/bin/env bash
# Plan-B dev prototype (graph-candidate verification) first, then phase 2 (standard sets + PropRAG).
set -uo pipefail
cd "$(dirname "$0")"
PY=~/venvs/specpath/bin/python
export VLLM_LOGGING_LEVEL=WARNING TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0
$PY -m py_compile scripts/plan_b_dev.py || exit 1
for IDX in runs/index/2wiki_300_o1000 runs/index/musique_400_o1300 runs/index/hotpotqa_400_o1300; do
  OUT=${IDX/index/planb}
  [ -f $OUT/summary.json ] && continue
  echo "[planb] $IDX $(date)"
  $PY -m scripts.plan_b_dev --index $IDX --n 300 2>&1 | tr '\r' '\n' | grep -vE 'it/s|s/it' | tail -5
done
echo "[planb done] $(date)"
bash run_std.sh > runs/run_std.log 2>&1
tail -20 runs/run_std.log
