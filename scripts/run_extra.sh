#!/usr/bin/env bash
# TKDE revision experiments for one reader (dev + test):
#  (1) pooled drafter: standard + cross-family drafts (8 per question), MC-CoT choose (tag _pool)
#  (2) equal-compute "self-drafting" baseline: the reader samples 4 answers itself, MC-CoT choose (tag _self);
#      self-consistency (majority vote) is computed offline from the same samples.
# usage: scripts/run_extra.sh <root e.g. runs/r2> <hf_model> <quant fp8|none>
# Environment READER_MAX_TOKENS / COT_MAX_TOKENS pass through (Granite: 1024 / 768).
cd "$(dirname "$0")/.."
PY=~/venvs/specpath/bin/python
ROOT=$1; export READER=$2; export READER_QUANT=$3
export RES=$ROOT/results
F='Error|Traceback'
$PY -m scripts.make_pool $ROOT 2>&1 | grep -E "pooled|$F"
for N in 2wiki_300_o1000 musique_300_o1000 hotpotqa_300_o1000 2wiki_1000 musique_1000 hotpotqa_1000; do
  echo "[extra $ROOT] $N $(date)"
  [ -f $RES/$N/choose_pool.jsonl ] || $PY -m scripts.choose --name $N --drafts $ROOT/results_pool/$N/specpath_nofallback.jsonl --tag _pool 2>&1 | tr '\r' '\n' | grep -E "wrote|questions have|$F"
  [ -f $ROOT/results_self/$N/specpath_nofallback.jsonl ] || $PY -m scripts.self_samples --name $N 2>&1 | tr '\r' '\n' | grep -E "self-samples|$F"
  [ -f $RES/$N/choose_self.jsonl ] || $PY -m scripts.choose --name $N --drafts $ROOT/results_self/$N/specpath_nofallback.jsonl --tag _self 2>&1 | tr '\r' '\n' | grep -E "wrote|questions have|$F"
done
for T in _pool _self; do $PY -m scripts.gate_explore $T | tee -a $ROOT/extra_results.txt; done
