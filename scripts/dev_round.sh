#!/usr/bin/env bash
# One tuning round on the 2Wiki dev set: all methods, then offline weight/threshold tuning.
cd "$(dirname "$0")/.."
bash run.sh 2wiki 300 all 1000 > runs/dev_2wiki_300.log 2>&1
tr '\r' '\n' < runs/dev_2wiki_300.log | grep -E 'answer recall|Error:' | tail -2
tr '\r' '\n' < runs/dev_2wiki_300.log | grep -A13 '^method '
~/venvs/specpath/bin/python -m scripts.tune --results runs/results/2wiki_300_o1000 --out configs/tuned_2wiki.json
