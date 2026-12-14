#!/usr/bin/env bash
# Official LightRAG baseline, resumed (2026-12-10). Job 71 hit its 16 h cap on 2Wiki (4,500/6,223 docs indexed) and
# was stopped during MuSiQue (3,500/11,525) so that job 70 (Qwen3-8B) could use the GPU. LightRAG's LLM cache and
# doc-status store make each dataset continue where it stopped. No time cap now; 2Wiki first (closest to done).
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
export TIKTOKEN_CACHE_DIR=$HOME/.cache/tiktoken
for DS in 2wiki_1000 musique_1000 hotpotqa_1000; do
  [ -f "runs/lightrag_${DS}.done" ] && continue
  ~/venvs/specpath/bin/vllm serve Qwen/Qwen2.5-7B-Instruct --quantization fp8 --port 8011 --max-model-len 16384 \
      --gpu-memory-utilization 0.72 --seed 0 > "runs/lightrag_server_${DS}.log" 2>&1 &
  SRV=$!
  for i in $(seq 1 90); do curl -sf localhost:8011/v1/models >/dev/null && break; sleep 10; done
  echo "[lightrag] $DS start $(date)"
  ~/venvs/lightrag/bin/python scripts/lightrag_run.py --ds $DS --conc 48 --par 12 >> "runs/lightrag_${DS}.log" 2>&1 \
      && touch "runs/lightrag_${DS}.done"
  echo "[lightrag] $DS exit $? $(date)"
  tail -n 3 "runs/lightrag_${DS}.log"
  kill $SRV; wait $SRV 2>/dev/null; sleep 15
  # evaluate whatever is finished after each dataset, so a partial baseline is usable early
  ~/venvs/specpath/bin/python -m scripts.lightrag_eval | tee runs/lightrag_eval.txt
done
true
