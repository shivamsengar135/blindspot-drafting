#!/usr/bin/env bash
# Run inside WSL Ubuntu. Usage: bash run.sh <dataset> <n> [methods] [offset] [extra run_eval args...]
# e.g.  bash run.sh 2wiki 300 all 1000      # dev/tuning set (disjoint from test)
#       bash run.sh musique 1000 all         # test set
set -euo pipefail
cd "$(dirname "$0")"
PY=~/venvs/specpath/bin/python
DS=${1:-2wiki}; N=${2:-100}; METHODS=${3:-naive,pathrag,specrag_text,specpath}; OFF=${4:-0}
shift $(( $# < 4 ? $# : 4 ))
NAME=${DS}_${N}
if [ "$OFF" != 0 ]; then NAME=${NAME}_o$OFF; fi
export VLLM_LOGGING_LEVEL=WARNING TOKENIZERS_PARALLELISM=false
# All models/datasets are pre-downloaded; never touch the (slow) network during runs.
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# No CUDA toolkit (nvcc) in WSL: avoid FlashInfer's JIT-compiled kernels, use PyTorch/Triton paths.
export VLLM_USE_FLASHINFER_SAMPLER=0
mkdir -p runs
[ -f runs/index/$NAME/graph.pkl ] || $PY -m scripts.build_index --dataset "$DS" --n "$N" --offset "$OFF"
$PY -m scripts.run_eval --index runs/index/$NAME --methods "$METHODS" "$@" 2>&1 | tee runs/eval_$NAME.log
