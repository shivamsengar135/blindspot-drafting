#!/usr/bin/env bash
# Dev comparison: standard vs complementary drafter, same selection (MC-CoT etc.) and same Abstain2Draft cascade.
cd "$(dirname "$0")/.."
PY=~/venvs/specpath/bin/python
for N in 2wiki_300_o1000 musique_300_o1000 hotpotqa_300_o1000; do
  [ -f runs/index/$N/graph.pkl ] || continue
  # make sure standard-drafter choose exists for this split
  [ -f runs/results/$N/choose.jsonl ] || $PY -m scripts.choose --name $N 2>&1 | tr '\r' '\n' | grep -E 'questions have|wrote|Error|Traceback'
  [ -f runs/results_comp/$N/summary.json ] || $PY -m scripts.run_eval --index runs/index/$N --methods specpath_nofallback --drafter runs/drafter_comp --config configs/tuned_distilled.json --out runs/results_comp/$N 2>&1 | tr '\r' '\n' | grep -E '^specpath|Error|Traceback'
  [ -f runs/results/$N/choose_comp.jsonl ] || $PY -m scripts.choose --name $N --drafts runs/results_comp/$N/specpath_nofallback.jsonl --tag _comp 2>&1 | tr '\r' '\n' | grep -E 'questions have|wrote|Error|Traceback'
  $PY -m scripts.oracle $N | head -2
  $PY -m scripts.oracle --ddir=results_comp $N | head -2
  $PY -m scripts.choose_eval $N $N:_comp | tee -a runs/comp_dev.txt
done
