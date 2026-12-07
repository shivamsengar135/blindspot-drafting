#!/usr/bin/env bash
# Reader sweep: one reader, standard (reader-independent) distilled drafter, dev + test.
# usage: scripts/run_reader.sh <tag> <hf_model> <quant fp8|none> [verifier_mem drafter_mem]
# Results under runs/rd_<tag>/ ; summary appended to runs/readers.txt by scripts.reader_summary.
cd "$(dirname "$0")/.."
PY=~/venvs/specpath/bin/python
TAG=$1; export READER=$2; export READER_QUANT=$3; VM=${4:-0.55}; DM=${5:-0.30}
export RES=runs/rd_$TAG/results
F='Error|Traceback'
ev() { $PY -m scripts.run_eval --verifier $READER --verifier-quant $READER_QUANT --verifier-mem $VM --drafter-mem $DM "$@" 2>&1 | tr '\r' '\n' | grep -E "^chainrag|^specpath|$F"; }
for N in 2wiki_300_o1000 musique_300_o1000 hotpotqa_300_o1000 2wiki_1000 musique_1000 hotpotqa_1000; do
  echo "[$TAG] $N $(date)"
  [ -f $RES/$N/chainrag.jsonl ] || ev --index runs/index/$N --methods chainrag --out $RES/$N
  [ -f $RES/$N/chainrag.jsonl ] || { echo "[$TAG] reader failed on $N"; exit 1; }
  [ -f $RES/$N/force_answer.jsonl ] || $PY -m scripts.force_answer --name $N 2>&1 | grep -E "force-answer|$F"
  [ -f runs/rd_$TAG/results_distilled/$N/summary.json ] || ev --index runs/index/$N --methods specpath_nofallback --drafter runs/drafter_distilled --config configs/tuned_distilled.json --out runs/rd_$TAG/results_distilled/$N
  [ -f $RES/$N/choose.jsonl ] || $PY -m scripts.choose --name $N --drafts runs/rd_$TAG/results_distilled/$N/specpath_nofallback.jsonl 2>&1 | grep -E "wrote|$F"
done
DDIR=runs/rd_$TAG/results_distilled $PY -m scripts.gate_explore '' | tee -a runs/readers_$TAG.txt
