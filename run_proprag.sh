#!/usr/bin/env bash
# Official PropRAG code on the HippoRAG/PropRAG standard sets, with the same local Qwen2.5-7B (FP8)
# for extraction and reading. The key file stays as shipped; the local vLLM server has no --api-key.
set -uo pipefail
cd "$(dirname "$0")"
ROOT=$PWD
PY=~/venvs/specpath/bin/python
export VLLM_LOGGING_LEVEL=WARNING TOKENIZERS_PARALLELISM=false
export OPENAI_API_KEY=EMPTY  # placeholder required by the openai client; the local vLLM server has no auth
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0
cd ~/baselines/PropRAG
for DS in ${@:-ours_2wiki ours_musique ours_hotpotqa 2wikimultihopqa musique hotpotqa}; do
  [ -f "$ROOT/runs/proprag_${DS}.done" ] && continue
  ~/venvs/specpath/bin/vllm serve Qwen/Qwen2.5-7B-Instruct --quantization fp8 --port 8011 --max-model-len 8192 \
      --gpu-memory-utilization 0.70 --seed 0 > "$ROOT/runs/proprag_server_${DS}.log" 2>&1 &
  SRV=$!
  for i in $(seq 1 90); do curl -sf localhost:8011/v1/models >/dev/null && break; sleep 10; done
  echo "[proprag] $DS start $(date)"
  timeout 10h $PY main.py --dataset $DS --llm_base_url http://localhost:8011/v1 --llm_name Qwen/Qwen2.5-7B-Instruct \
      --embedding_name facebook/contriever --use_propositions --use_beam_search > "$ROOT/runs/proprag_${DS}.log" 2>&1 \
      && touch "$ROOT/runs/proprag_${DS}.done"
  echo "[proprag] $DS exit $? $(date)"
  kill $SRV; wait $SRV 2>/dev/null; sleep 15
  tail -5 "$ROOT/runs/proprag_${DS}.log"
done
echo "[proprag all done] $(date)"
