#!/usr/bin/env bash
# TKDE revision: official LightRAG baseline (the standard graph-RAG baseline in recent TKDE papers) on our three
# test splits with the same Qwen2.5-7B FP8 server and Contriever embeddings. Each dataset is capped at 8 h.
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
for DS in 2wiki_1000 musique_1000 hotpotqa_1000; do
  [ -f "runs/lightrag_${DS}.done" ] && continue
  ~/venvs/specpath/bin/vllm serve Qwen/Qwen2.5-7B-Instruct --quantization fp8 --port 8011 --max-model-len 16384 \
      --gpu-memory-utilization 0.72 --seed 0 > "runs/lightrag_server_${DS}.log" 2>&1 &
  SRV=$!
  for i in $(seq 1 90); do curl -sf localhost:8011/v1/models >/dev/null && break; sleep 10; done
  echo "[lightrag] $DS start $(date)"
  timeout 8h ~/venvs/lightrag/bin/python scripts/lightrag_run.py --ds $DS > "runs/lightrag_${DS}.log" 2>&1 \
      && touch "runs/lightrag_${DS}.done"
  echo "[lightrag] $DS exit $? $(date)"
  tail -n 3 "runs/lightrag_${DS}.log"
  kill $SRV; wait $SRV 2>/dev/null; sleep 15
done
~/venvs/specpath/bin/python -m scripts.lightrag_eval | tee runs/lightrag_eval.txt
true
