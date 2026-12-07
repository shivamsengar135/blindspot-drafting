#!/usr/bin/env bash
# Unattended job queue: runs jobs/NN_name.sh in lexical order, one at a time (the GPU is shared).
# Each finished job gets jobs/NN_name.done (exit 0) or jobs/NN_name.fail; logs in runs/jobs/NN_name.log.
# Add, rename or remove job files at any time; create jobs/STOP to stop after the current job.
cd "$(dirname "$0")"
mkdir -p jobs runs/jobs
export VLLM_LOGGING_LEVEL=WARNING TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0
export OPENAI_API_KEY=EMPTY  # placeholder for local OpenAI-compatible vLLM servers (no auth)
echo "[queue start] $(date)"
while [ ! -f jobs/STOP ]; do
  next=""
  for j in $(ls jobs/*.sh 2>/dev/null | sort); do
    b=${j%.sh}
    [ -f $b.done ] || [ -f $b.fail ] || { next=$j; break; }
  done
  if [ -z "$next" ]; then sleep 60; continue; fi
  b=${next%.sh}; n=$(basename $b)
  sed -i 's/\r$//' $next
  echo "[job start] $n $(date)"
  bash $next > runs/jobs/$n.log 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then touch $b.done; else echo $rc > $b.fail; fi
  echo "[job end] $n rc=$rc $(date)"
  # never leave a vLLM server behind for the next job
  pkill -f "[v]llm serve" 2>/dev/null; sleep 5
done
echo "[queue stop] $(date)"
