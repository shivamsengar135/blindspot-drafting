#!/usr/bin/env bash
# Same as run_reader.sh plus a 6th arg: reader KV-cache GiB (run_eval's default 2.5 is too small for
# readers without GQA, e.g. OLMo-3-7B needs ~4 GiB for 8192 tokens).
# usage: scripts/run_reader_kv.sh <tag> <hf_model> <quant> <verifier_mem> <drafter_mem> <kv_gb>
cd "$(dirname "$0")/.."
PY=~/venvs/specpath/bin/python
TAG=$1; export READER=$2; export READER_QUANT=$3; VM=${4:-0.55}; DM=${5:-0.30}; KV=${6:-2.5}
export RES=runs/rd_$TAG/results
F='Error|Traceback'
ev() { $PY -m scripts.run_eval --verifier $READER --verifier-quant $READER_QUANT --verifier-mem $VM --drafter-mem $DM --verifier-kv-gb $KV "$@" 2>&1 | tr '\r' '\n' | grep -E "^chainrag|^specpath|$F"; }
for N in 2wiki_300_o1000 musique_300_o1000 hotpotqa_300_o1000 2wiki_1000 musique_1000 hotpotqa_1000; do
  echo "[$TAG] $N $(date)"
  [ -f $RES/$N/chainrag.jsonl ] || ev --index runs/index/$N --methods chainrag --out $RES/$N
  [ -f $RES/$N/chainrag.jsonl ] || { echo "[$TAG] reader failed on $N"; exit 1; }
  [ -f $RES/$N/force_answer.jsonl ] || $PY -m scripts.force_answer --name $N 2>&1 | grep -E "force-answer|$F"
  [ -f runs/rd_$TAG/results_distilled/$N/summary.json ] || ev --index runs/index/$N --methods specpath_nofallback --drafter runs/drafter_distilled --config configs/tuned_distilled.json --out runs/rd_$TAG/results_distilled/$N
  [ -f $RES/$N/choose.jsonl ] || $PY -m scripts.choose --name $N --drafts runs/rd_$TAG/results_distilled/$N/specpath_nofallback.jsonl 2>&1 | grep -E "wrote|$F"
done
DDIR=runs/rd_$TAG/results_distilled $PY -m scripts.gate_explore '' | tee -a runs/readers_$TAG.txt
