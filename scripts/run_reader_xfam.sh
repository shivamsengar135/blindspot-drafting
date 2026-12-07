#!/usr/bin/env bash
# Cross-family (SmolLM3-3B) drafter for an already-evaluated reader: drafts scored by this reader, MC-CoT choose,
# then the global rule. The reader outputs (chainrag, force_answer) already exist under <root>/results.
# usage: scripts/run_reader_xfam.sh <root e.g. runs/rd_qwen25_14b> <hf_model> <quant fp8|none> <verifier_mem> <drafter_mem>
cd "$(dirname "$0")/.."
PY=~/venvs/specpath/bin/python
ROOT=$1; export READER=$2; export READER_QUANT=$3; VM=$4; DM=$5; KV=${6:-2.5}  # optional reader KV-cache GiB
export RES=$ROOT/results
F='Error|Traceback'
for N in 2wiki_300_o1000 musique_300_o1000 hotpotqa_300_o1000 2wiki_1000 musique_1000 hotpotqa_1000; do
  echo "[xfam $ROOT] $N $(date)"
  [ -f $RES/$N/chainrag.jsonl ] || { echo "missing reader output $RES/$N"; exit 1; }
  [ -f $ROOT/results_xfam/$N/summary.json ] || $PY -m scripts.run_eval --verifier $READER --verifier-quant $READER_QUANT \
      --verifier-mem $VM --drafter-mem $DM --verifier-kv-gb $KV --index runs/index/$N --methods specpath_nofallback --drafter runs/drafter_xfam \
      --config configs/tuned_distilled.json --out $ROOT/results_xfam/$N 2>&1 | tr '\r' '\n' | grep -E "^specpath|$F"
  [ -f $ROOT/results_xfam/$N/summary.json ] || { echo "drafting failed on $N"; exit 1; }
  [ -f $RES/$N/choose_xfam.jsonl ] || $PY -m scripts.choose --name $N --drafts $ROOT/results_xfam/$N/specpath_nofallback.jsonl --tag _xfam 2>&1 | tr '\r' '\n' | grep -E "wrote|$F"
done
$PY -m scripts.gate_explore _xfam | tee -a $ROOT/xfam_results.txt
