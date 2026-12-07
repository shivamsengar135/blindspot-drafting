#!/usr/bin/env bash
# Official HippoRAG 2 on the standard sets with the same local Qwen2.5-7B FP8 + Contriever.
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=~/venvs/specpath/bin/python
cd ~/baselines/HippoRAG
for DS in ${HDS:-ours_2wiki ours_musique ours_hotpotqa 2wikimultihopqa musique hotpotqa}; do
  [ -f "$ROOT/runs/hipporag_${DS}.done" ] && continue
  ~/venvs/specpath/bin/vllm serve Qwen/Qwen2.5-7B-Instruct --quantization fp8 --port 8011 --max-model-len 8192 \
      --gpu-memory-utilization 0.70 --seed 0 > "$ROOT/runs/hipporag_server_${DS}.log" 2>&1 &
  SRV=$!
  for i in $(seq 1 90); do curl -sf localhost:8011/v1/models >/dev/null && break; sleep 10; done
  echo "[hipporag] $DS start $(date)"
  PRED_OUT="$ROOT/runs/hipporag_${DS}_pred.jsonl" timeout 10h $PY main.py --dataset $DS --llm_base_url http://localhost:8011/v1 --llm_name Qwen/Qwen2.5-7B-Instruct \
      --embedding_name facebook/contriever --embedding_provider contriever --save_dir outputs_qwen7b \
      --force_index_from_scratch true \
      > "$ROOT/runs/hipporag_${DS}.log" 2>&1 && touch "$ROOT/runs/hipporag_${DS}.done"
  echo "[hipporag] $DS exit $? $(date)"
  kill $SRV; wait $SRV 2>/dev/null; sleep 15
  tail -c 3000 "$ROOT/runs/hipporag_${DS}.log" | tr '\r' '\n' | grep -iE "ExactMatch|F1|Recall|Error" | tail -5
done
ls "$ROOT"/runs/hipporag_*.done
