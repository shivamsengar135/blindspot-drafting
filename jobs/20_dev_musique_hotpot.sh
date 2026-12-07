#!/usr/bin/env bash
# Abstain2Draft dev checks on MuSiQue and HotpotQA (300 q at offset 1000; disjoint from test and distillation pool).
set -o pipefail
cd "$(dirname "$0")/.."
PY=~/venvs/specpath/bin/python
DR=runs/drafter_distilled
for DS in musique hotpotqa; do
  N=${DS}_300_o1000
  [ -f runs/index/$N/graph.pkl ] || { echo "[dev index] $DS $(date)"; $PY -m scripts.build_index --dataset $DS --n 300 --offset 1000 2>&1 | tr '\r' '\n' | grep -vE 'it/s|s/it' | tail -5; }
  [ -f runs/results/$N/summary.json ] || { echo "[dev read] $DS $(date)"; $PY -m scripts.run_eval --index runs/index/$N --methods naive,pathrag,chainrag --out runs/results/$N 2>&1 | tr '\r' '\n' | grep -vE 'it/s|s/it' > runs/dev_$N.log; tail -6 runs/dev_$N.log; }
  [ -f runs/results_distilled/$N/summary.json ] || { echo "[dev drafts] $DS $(date)"; $PY -m scripts.run_eval --index runs/index/$N --methods specpath_nofallback --drafter $DR --config configs/tuned_distilled.json --out runs/results_distilled/$N 2>&1 | tr '\r' '\n' | grep -vE 'it/s|s/it' > runs/devd_$N.log; tail -4 runs/devd_$N.log; }
  [ -f runs/results/$N/force_answer.jsonl ] || $PY -m scripts.force_answer --name $N 2>&1 | tr '\r' '\n' | grep -E 'force-answer|Traceback|Error'
  $PY -m scripts.cascade_vs_force $N | tee -a runs/dev_cascade.txt
done
