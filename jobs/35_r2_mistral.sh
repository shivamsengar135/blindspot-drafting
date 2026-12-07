#!/usr/bin/env bash
# Generality: a second reader family (Mistral-7B-Instruct-v0.3). Same graph index, same teacher rationales,
# same 3B drafter base. The standard drafter (random 6000) is reader-independent and reused; the complementary
# drafter is retrained on THIS reader's failures on the distillation pool. Results root: runs/r2/.
cd "$(dirname "$0")/.."
PY=~/venvs/specpath/bin/python
export READER=mistralai/Mistral-7B-Instruct-v0.3
export RES=runs/r2/results
F='Error|Traceback'
ev() { $PY -m scripts.run_eval --verifier $READER "$@" 2>&1 | tr '\r' '\n' | grep -E "^chainrag|^specpath|$F"; }
# 1) reader on the distillation pool -> complementary data -> train
for DS in 2wiki musique hotpotqa; do
  N=${DS}_400_o1300
  [ -f $RES/$N/chainrag.jsonl ] || ev --index runs/index/$N --methods chainrag --out $RES/$N
done
[ -s runs/r2/distill_comp/all.jsonl ] || $PY -m scripts.make_complementary --out runs/r2/distill_comp/all.jsonl
[ -f runs/r2/drafter_comp/config.json ] || $PY -m scripts.train_drafter --data runs/r2/distill_comp/all.jsonl --out runs/r2/drafter_comp 2>&1 | tr '\r' '\n' | grep -vE 'it/s|s/it' | tail -3
# 2) dev then test: reader, forced re-ask, drafts from both drafters (scored by this reader), choose, eval
for N in 2wiki_300_o1000 musique_300_o1000 hotpotqa_300_o1000 2wiki_1000 musique_1000 hotpotqa_1000; do
  echo "[r2] $N $(date)"
  [ -f $RES/$N/chainrag.jsonl ] || ev --index runs/index/$N --methods chainrag --out $RES/$N
  [ -f $RES/$N/force_answer.jsonl ] || $PY -m scripts.force_answer --name $N 2>&1 | grep -E "force-answer|$F"
  [ -f runs/r2/results_distilled/$N/summary.json ] || ev --index runs/index/$N --methods specpath_nofallback --drafter runs/drafter_distilled --config configs/tuned_distilled.json --out runs/r2/results_distilled/$N
  [ -f runs/r2/results_comp/$N/summary.json ] || ev --index runs/index/$N --methods specpath_nofallback --drafter runs/r2/drafter_comp --config configs/tuned_distilled.json --out runs/r2/results_comp/$N
  [ -f $RES/$N/choose.jsonl ] || $PY -m scripts.choose --name $N --drafts runs/r2/results_distilled/$N/specpath_nofallback.jsonl 2>&1 | grep -E "wrote|$F"
  [ -f $RES/$N/choose_comp.jsonl ] || $PY -m scripts.choose --name $N --drafts runs/r2/results_comp/$N/specpath_nofallback.jsonl --tag _comp 2>&1 | grep -E "wrote|$F"
  $PY -m scripts.choose_eval $N $N:_comp | grep -E 'n=|reader|oracle|mc_cot' | tee -a runs/r2_results.txt
done
