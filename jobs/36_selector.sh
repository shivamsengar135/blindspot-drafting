#!/usr/bin/env bash
# Selection is the bottleneck (oracle 65-67 vs ~50). Build a fresh labelled selection split (600 q/dataset at
# offset 1700: disjoint from test 0-999, dev 1000-1299, drafter pool 1300-1699), log candidates with both drafters,
# train a 3B Yes/No answer verifier on it, score every candidate on dev/test, then fit the selector.
cd "$(dirname "$0")/.."
PY=~/venvs/specpath/bin/python
F='Error|Traceback'
SEL=""
for DS in 2wiki musique hotpotqa; do
  N=${DS}_600_o1700; SEL="$SEL $N"
  echo "[sel] $N $(date)"
  [ -f runs/index/$N/graph.pkl ] || $PY -m scripts.build_index --dataset $DS --n 600 --offset 1700 2>&1 | tr '\r' '\n' | grep -E "questions|$F" | tail -3
  [ -f runs/results/$N/chainrag.jsonl ] || $PY -m scripts.run_eval --index runs/index/$N --methods chainrag --out runs/results/$N 2>&1 | tr '\r' '\n' | grep -E "^chainrag|$F"
  [ -f runs/results/$N/force_answer.jsonl ] || $PY -m scripts.force_answer --name $N 2>&1 | grep -E "force-answer|$F"
  [ -f runs/results_distilled/$N/summary.json ] || $PY -m scripts.run_eval --index runs/index/$N --methods specpath_nofallback --drafter runs/drafter_distilled --config configs/tuned_distilled.json --out runs/results_distilled/$N 2>&1 | tr '\r' '\n' | grep -E "^specpath|$F"
  [ -f runs/results_comp/$N/summary.json ] || $PY -m scripts.run_eval --index runs/index/$N --methods specpath_nofallback --drafter runs/drafter_comp --config configs/tuned_distilled.json --out runs/results_comp/$N 2>&1 | tr '\r' '\n' | grep -E "^specpath|$F"
  [ -f runs/results/$N/choose.jsonl ] || $PY -m scripts.choose --name $N 2>&1 | grep -E "wrote|$F"
  [ -f runs/results/$N/choose_comp.jsonl ] || $PY -m scripts.choose --name $N --drafts runs/results_comp/$N/specpath_nofallback.jsonl --tag _comp 2>&1 | grep -E "wrote|$F"
done
[ -s runs/verifier/train.jsonl ] || $PY -m scripts.verifier data --names $SEL --out runs/verifier/train.jsonl 2>&1 | grep -E "wrote|$F"
[ -f runs/verifier3b/config.json ] || $PY -m scripts.train_drafter --data runs/verifier/train.jsonl --out runs/verifier3b --max-examples 100000 --max-len 3072 2>&1 | tr '\r' '\n' | grep -vE 'it/s|s/it' | tail -4
$PY -m scripts.verifier score --model runs/verifier3b --names 2wiki_300_o1000 musique_300_o1000 hotpotqa_300_o1000 2wiki_1000 musique_1000 hotpotqa_1000 2>&1 | grep -E "scored|$F"
echo "[sel] done $(date)"
