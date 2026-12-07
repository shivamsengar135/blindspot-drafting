#!/usr/bin/env bash
# Complementary distillation: reader on the distillation pool -> error-targeted data -> train 3B drafter.
set -o pipefail
cd "$(dirname "$0")/.."
PY=~/venvs/specpath/bin/python
for DS in 2wiki musique hotpotqa; do
  N=${DS}_400_o1300
  [ -f runs/results/$N/chainrag.jsonl ] || $PY -m scripts.run_eval --index runs/index/$N --methods chainrag --out runs/results/$N 2>&1 | tr '\r' '\n' | grep -E '^chainrag|answer recall|Error|Traceback'
done
[ -s runs/distill_comp/all.jsonl ] || $PY -m scripts.make_complementary --out runs/distill_comp/all.jsonl
[ -f runs/drafter_comp/config.json ] || $PY -m scripts.train_drafter --data runs/distill_comp/all.jsonl --out runs/drafter_comp 2>&1 | tr '\r' '\n' | grep -vE 'it/s|s/it' | tail -15
ls runs/drafter_comp
