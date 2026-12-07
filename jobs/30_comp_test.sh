#!/usr/bin/env bash
# TEST (first 1000 per dataset). Rule fixed on dev beforehand: complementary drafter + MC-CoT selection (mc_cot@0.0).
# Also the standard drafter + MC-CoT, so the budget-matched comparison can be reported.
cd "$(dirname "$0")/.."
PY=~/venvs/specpath/bin/python
for N in 2wiki_1000 musique_1000 hotpotqa_1000; do
  echo "[test] $N $(date)"
  [ -f runs/results_comp/$N/summary.json ] || $PY -m scripts.run_eval --index runs/index/$N --methods specpath_nofallback --drafter runs/drafter_comp --config configs/tuned_distilled.json --out runs/results_comp/$N 2>&1 | tr '\r' '\n' | grep -E '^specpath|Error|Traceback'
  [ -f runs/results/$N/choose.jsonl ] || $PY -m scripts.choose --name $N 2>&1 | tr '\r' '\n' | grep -E 'questions have|wrote|Error|Traceback'
  [ -f runs/results/$N/choose_comp.jsonl ] || $PY -m scripts.choose --name $N --drafts runs/results_comp/$N/specpath_nofallback.jsonl --tag _comp 2>&1 | tr '\r' '\n' | grep -E 'questions have|wrote|Error|Traceback'
  $PY -m scripts.oracle $N | head -1
  $PY -m scripts.oracle --ddir=results_comp $N | head -1
  $PY -m scripts.choose_eval $N $N:_comp | tee -a runs/comp_test.txt
done
