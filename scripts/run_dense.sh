#!/usr/bin/env bash
# Retriever-robustness (TKDE revision): BSD on top of plain dense retrieval instead of graph paths.
# Reader = naive dense RAG (top-5 Contriever passages); drafts = Speculative-RAG text subsets of the top-10
# passages written by the same distilled drafter; force + MC-CoT selection read the same top-5 passages
# (EVIDENCE=dense). The frozen global rule (1, 0) is applied unchanged; test sets only.
# usage: scripts/run_dense.sh <root e.g. runs/r2> <hf_model> <quant fp8|none> [vm dm]
cd "$(dirname "$0")/.."
PY=~/venvs/specpath/bin/python
ROOT=$1; export READER=$2; export READER_QUANT=$3; VM=${4:-0.55}; DM=${5:-0.30}
export EVIDENCE=dense
D=$ROOT/dense
export RES=$D/results
F='Error|Traceback'
for N in 2wiki_1000 musique_1000 hotpotqa_1000; do
  echo "[dense $ROOT] $N $(date)"
  if [ ! -f $D/raw/$N/summary.json ]; then
    $PY -m scripts.run_eval --verifier $READER --verifier-quant $READER_QUANT --verifier-mem $VM --drafter-mem $DM \
      --index runs/index/$N --methods naive,specrag_text --drafter runs/drafter_distilled --out $D/raw/$N 2>&1 \
      | tr '\r' '\n' | grep -E "^naive|^specrag|$F"
  fi
  mkdir -p $RES/$N $D/results_distilled/$N
  [ -f $RES/$N/chainrag.jsonl ] || cp $D/raw/$N/naive.jsonl $RES/$N/chainrag.jsonl
  [ -f $D/results_distilled/$N/specpath_nofallback.jsonl ] || cp $D/raw/$N/specrag_text.jsonl $D/results_distilled/$N/specpath_nofallback.jsonl
  [ -f $RES/$N/force_answer.jsonl ] || $PY -m scripts.force_answer --name $N 2>&1 | grep -E "force-answer|$F"
  [ -f $RES/$N/choose.jsonl ] || $PY -m scripts.choose --name $N --drafts $D/results_distilled/$N/specpath_nofallback.jsonl 2>&1 | tr '\r' '\n' | grep -E "wrote|$F"
done
$PY -m scripts.dense_eval $RES | tee $D/dense_results.txt
