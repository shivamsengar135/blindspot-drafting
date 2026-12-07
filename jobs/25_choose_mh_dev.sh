#!/usr/bin/env bash
cd "$(dirname "$0")/.."
PY=~/venvs/specpath/bin/python
for N in musique_300_o1000 hotpotqa_300_o1000; do
  [ -f runs/results/$N/choose.jsonl ] || $PY -m scripts.choose --name $N 2>&1 | tr '\r' '\n' | grep -vE 'it/s|s/it|%\|'
done
$PY -m scripts.choose_eval 2wiki_300_o1000 musique_300_o1000 hotpotqa_300_o1000 | tee runs/choose_dev_all.txt
