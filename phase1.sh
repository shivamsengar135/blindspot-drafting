#!/usr/bin/env bash
# Phase 1 queue (unattended, resumable). Waits for run_proprag.sh, then:
#  a) Abstain2Draft dev checks on MuSiQue and HotpotQA (300 q at offset 1000, disjoint from test & distillation)
#  b) official HippoRAG 2 on the standard sets with the same local Qwen2.5-7B FP8 + Contriever
set -uo pipefail
cd "$(dirname "$0")"
ROOT=$PWD
PY=~/venvs/specpath/bin/python
export VLLM_LOGGING_LEVEL=WARNING TOKENIZERS_PARALLELISM=false
export OPENAI_API_KEY=EMPTY  # placeholder required by the openai client; the local vLLM server has no auth
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0
while pgrep -f "run_proprag.sh" >/dev/null; do sleep 120; done
DR=runs/drafter_distilled
echo "[phase1 start] $(date)"
for DS in musique hotpotqa; do
  N=${DS}_300_o1000
  [ -f runs/index/$N/graph.pkl ] || { echo "[dev index] $DS $(date)"; $PY -m scripts.build_index --dataset $DS --n 300 --offset 1000; }
  [ -f runs/results/$N/summary.json ] || { echo "[dev chainrag] $DS $(date)"; $PY -m scripts.run_eval --index runs/index/$N --methods naive,pathrag,chainrag --out runs/results/$N 2>&1 | tr '\r' '\n' | grep -vE 'it/s|s/it' > runs/dev_$N.log; }
  [ -f runs/results_distilled/$N/summary.json ] || { echo "[dev drafts] $DS $(date)"; $PY -m scripts.run_eval --index runs/index/$N --methods specpath_nofallback --drafter $DR --config configs/tuned_distilled.json --out runs/results_distilled/$N 2>&1 | tr '\r' '\n' | grep -vE 'it/s|s/it' > runs/devd_$N.log; }
  [ -f runs/results/$N/force_answer.jsonl ] || $PY -m scripts.force_answer --name $N 2>&1 | tr '\r' '\n' | grep -E 'force-answer|Traceback|Error'
  $PY -m scripts.cascade_vs_force $N | tee -a runs/dev_cascade.txt
done

cd ~/baselines/HippoRAG
for DS in 2wikimultihopqa musique hotpotqa; do
  [ -f "$ROOT/runs/hipporag_${DS}.done" ] && continue
  ~/venvs/specpath/bin/vllm serve Qwen/Qwen2.5-7B-Instruct --quantization fp8 --port 8011 --max-model-len 8192 \
      --gpu-memory-utilization 0.70 --seed 0 > "$ROOT/runs/hipporag_server_${DS}.log" 2>&1 &
  SRV=$!
  for i in $(seq 1 90); do curl -sf localhost:8011/v1/models >/dev/null && break; sleep 10; done
  echo "[hipporag] $DS start $(date)"
  timeout 10h $PY main.py --dataset $DS --llm_base_url http://localhost:8011/v1 --llm_name Qwen/Qwen2.5-7B-Instruct \
      --embedding_name facebook/contriever --embedding_provider contriever --save_dir outputs_qwen7b \
      > "$ROOT/runs/hipporag_${DS}.log" 2>&1 && touch "$ROOT/runs/hipporag_${DS}.done"
  echo "[hipporag] $DS exit $? $(date)"
  kill $SRV; wait $SRV 2>/dev/null; sleep 15
  grep -iE "ExactMatch|F1|Recall" "$ROOT/runs/hipporag_${DS}.log" | tail -4
done
echo "[phase1 done] $(date)"
