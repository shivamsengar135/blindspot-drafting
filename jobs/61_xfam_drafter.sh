#!/usr/bin/env bash
# Cross-family drafter (blind-spot overlap test). The standard drafter is Qwen2.5-3B, the same family as the
# Qwen readers, where the rule's gain vanishes. Train SmolLM3-3B (ungated, Apache-2.0) on the SAME distillation
# data (runs/distill/*.jsonl, random 6000, same recipe), then rerun the Qwen2.5-7B reader pipeline with it.
# Prediction if overlap drives the gain: echo% falls and the rule's gain over A2D rises for the Qwen reader.
set -o pipefail
cd "$(dirname "$0")/.."
PY=~/venvs/specpath/bin/python
BASE=HuggingFaceTB/SmolLM3-3B
F='Error|Traceback'
export HF_HUB_DISABLE_XET=1  # the Xet CDN failed once (CAS client error); plain HTTP download works
$PY -c "from huggingface_hub import snapshot_download as s; print(s('$BASE', allow_patterns=['*.json','*.safetensors','*.jinja','*.txt','tokenizer*']))" || exit 1
[ -f runs/drafter_xfam/config.json ] || $PY -m scripts.train_drafter --base $BASE --data 'runs/distill/*.jsonl' --out runs/drafter_xfam 2>&1 | tr '\r' '\n' | grep -vE 'it/s|s/it' | tail -8
[ -f runs/drafter_xfam/config.json ] || { echo "training failed"; exit 1; }
for N in 2wiki_300_o1000 musique_300_o1000 hotpotqa_300_o1000 2wiki_1000 musique_1000 hotpotqa_1000; do
  echo "[xfam] $N $(date)"
  [ -f runs/results_xfam/$N/summary.json ] || $PY -m scripts.run_eval --index runs/index/$N --methods specpath_nofallback --drafter runs/drafter_xfam --config configs/tuned_distilled.json --out runs/results_xfam/$N 2>&1 | tr '\r' '\n' | grep -E "^specpath|$F"
  [ -f runs/results_xfam/$N/summary.json ] || { echo "drafting failed on $N"; exit 1; }
  [ -f runs/results/$N/choose_xfam.jsonl ] || $PY -m scripts.choose --name $N --drafts runs/results_xfam/$N/specpath_nofallback.jsonl --tag _xfam 2>&1 | tr '\r' '\n' | grep -E "wrote|$F"
done
$PY -m scripts.gate_explore _xfam | tee runs/xfam_results.txt
