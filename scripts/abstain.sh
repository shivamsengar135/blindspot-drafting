#!/usr/bin/env bash
cd "$(dirname "$0")/.."
export VLLM_LOGGING_LEVEL=WARNING TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0
PY=~/venvs/specpath/bin/python
[ -f runs/results/2wiki_300_o1000/force_answer.jsonl ] || $PY -m scripts.force_answer --name 2wiki_300_o1000 2>&1 | tr '\r' '\n' | grep -E 'force-answer|Traceback|Error'
$PY -m scripts.cascade_vs_force 2wiki_300_o1000
