#!/usr/bin/env bash
# Abstention-cascade baseline: force the 7B to answer on its abstained questions (all three test sets).
set -uo pipefail
cd "$(dirname "$0")"
PY=~/venvs/specpath/bin/python
export VLLM_LOGGING_LEVEL=WARNING TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0
for N in 2wiki_1000 musique_1000 hotpotqa_1000; do
  $PY -m scripts.force_answer --name $N 2>&1 | tr '\r' '\n' | grep -E 'force-answer|Traceback|Error' | tail -3
done
$PY -m scripts.abstain_cascade 2wiki_1000 musique_1000 hotpotqa_1000
