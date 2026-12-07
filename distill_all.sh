#!/usr/bin/env bash
# Drafter-distillation phase, end to end and resumable (each finished step is skipped on rerun):
#  1. index 400 extra dev-pool questions per dataset (offset 1300, disjoint from test & tuning)
#  2. 7B teacher writes gold-conditioned rationales for every draft subset  -> runs/distill/*.jsonl
#  3. LoRA-distil Qwen2.5-3B on them                                        -> runs/drafter_distilled
#  4. evaluate drafting methods with the distilled drafter on 2Wiki dev, re-tune weights
#  5. evaluate on the three 1000-question test sets, significance vs ChainRAG
set -euo pipefail
cd "$(dirname "$0")"
PY=~/venvs/specpath/bin/python
export VLLM_LOGGING_LEVEL=WARNING TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0
$PY -m py_compile scripts/distill_data.py scripts/train_drafter.py specpath/methods.py
wait_gpu() {
  local streak=0 used
  while [ $streak -lt 2 ]; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    if pgrep -f "venvs/halluc/bin/python" >/dev/null || [ "$used" -gt 4000 ]; then streak=0; else streak=$((streak + 1)); fi
    [ $streak -lt 2 ] && sleep 60
  done
  return 0
}
mkdir -p runs/distill runs/results_distilled configs
DR=runs/drafter_distilled
METHODS=chainrag,specrag_text,specpath,specpath_nostruct,specpath_novote,specpath_nofallback,specpath_randgroup

for DS in 2wiki musique hotpotqa; do
  [ -f runs/index/${DS}_400_o1300/graph.pkl ] || { wait_gpu; echo "[index] $DS $(date)"; $PY -m scripts.build_index --dataset $DS --n 400 --offset 1300; }
  [ -s runs/distill/$DS.jsonl ] || { wait_gpu; echo "[teacher] $DS $(date)"; $PY -m scripts.distill_data --index runs/index/${DS}_400_o1300 --out runs/distill/$DS.jsonl; }
done

[ -f $DR/config.json ] || { wait_gpu; echo "[train] $(date)"; $PY -m scripts.train_drafter --data runs/distill/2wiki.jsonl runs/distill/musique.jsonl runs/distill/hotpotqa.jsonl --out $DR; }

DEV=runs/results_distilled/2wiki_300_o1000
if [ ! -f $DEV/summary.json ]; then
  wait_gpu; echo "[dev eval] $(date)"
  $PY -m scripts.run_eval --index runs/index/2wiki_300_o1000 --methods chainrag,specrag_text,specpath --drafter $DR --out $DEV
fi
[ -f configs/tuned_distilled.json ] || $PY -m scripts.tune --results $DEV --out configs/tuned_distilled.json

for DS in 2wiki musique hotpotqa; do
  OUT=runs/results_distilled/${DS}_1000
  [ -f $OUT/summary.json ] && continue
  wait_gpu; echo "[test eval] $DS $(date)"
  $PY -m scripts.run_eval --index runs/index/${DS}_1000 --methods $METHODS --drafter $DR \
      --config configs/tuned_distilled.json --out $OUT 2>&1 | tr '\r' '\n' | grep -vE 'it/s|s/it' > runs/distilled_${DS}_1000.log
  grep -A9 '^method ' runs/distilled_${DS}_1000.log
done
D="runs/results_distilled/2wiki_1000 runs/results_distilled/musique_1000 runs/results_distilled/hotpotqa_1000"
$PY -m scripts.significance specpath chainrag $D
$PY -m scripts.significance specrag_text chainrag $D
echo "[all done] $(date)"
