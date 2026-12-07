#!/usr/bin/env bash
# Phase 2: the published HippoRAG 2 / PropRAG benchmark setting (1000 fixed questions + shared corpus).
#  a) our retrieval (code key chainrag) + naive + PathRAG-style on the standard sets
# Drafting methods are NOT run here: the standard sets overlap our distillation pool (41-170 questions).
# Starts only after distill_all.sh has finished. Resumable.
set -uo pipefail
cd "$(dirname "$0")"
ROOT=$PWD
PY=~/venvs/specpath/bin/python
export VLLM_LOGGING_LEVEL=WARNING TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0
while pgrep -f "distill_all.sh" >/dev/null; do sleep 120; done
wait_gpu() {
  local streak=0 used
  while [ $streak -lt 2 ]; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    if pgrep -f "venvs/halluc/bin/python" >/dev/null || [ "$used" -gt 4000 ]; then streak=0; else streak=$((streak + 1)); fi
    [ $streak -lt 2 ] && sleep 60
  done
  return 0
}
echo "[phase2 start] $(date)"
for DS in std_2wiki std_musique std_hotpotqa; do
  OUT=runs/results/${DS}_1000
  [ -f $OUT/summary.json ] && continue
  wait_gpu
  [ -f runs/index/${DS}_1000/graph.pkl ] || $PY -m scripts.build_index --dataset $DS --n 1000
  $PY -m scripts.run_eval --index runs/index/${DS}_1000 --methods naive,pathrag,chainrag --out $OUT 2>&1 \
     | tr '\r' '\n' | grep -vE 'it/s|s/it' > runs/std_${DS}.log
  grep -E 'answer recall' runs/std_${DS}.log; grep -A4 '^method ' runs/std_${DS}.log
done

# ---- official PropRAG code, same local Qwen2.5-7B (FP8) for extraction and reading ----
# Its key file stays as shipped (empty); the local vLLM server is started without --api-key.
cd ~/baselines/PropRAG
for DS in 2wikimultihopqa musique hotpotqa; do
  [ -f "$ROOT/runs/proprag_${DS}.done" ] && continue
  wait_gpu
  ~/venvs/specpath/bin/vllm serve Qwen/Qwen2.5-7B-Instruct --quantization fp8 --port 8011 --max-model-len 8192 \
      --gpu-memory-utilization 0.70 --seed 0 > "$ROOT/runs/proprag_server_${DS}.log" 2>&1 &
  SRV=$!
  for i in $(seq 1 90); do curl -sf localhost:8011/v1/models >/dev/null && break; sleep 10; done
  echo "[proprag] $DS $(date)"
  timeout 8h $PY main.py --dataset $DS --llm_base_url http://localhost:8011/v1 --llm_name Qwen/Qwen2.5-7B-Instruct \
      --embedding_name facebook/contriever --use_propositions --use_beam_search > "$ROOT/runs/proprag_${DS}.log" 2>&1 \
      && touch "$ROOT/runs/proprag_${DS}.done"
  kill $SRV; wait $SRV 2>/dev/null; sleep 15
  grep -iE "ExactMatch|F1|recall" "$ROOT/runs/proprag_${DS}.log" | tail -4
done
echo "[phase2 done] $(date)"
