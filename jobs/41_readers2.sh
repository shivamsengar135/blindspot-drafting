#!/usr/bin/env bash
# Second pass of the reader sweep for the two readers that failed in job 39.
# OLMo-3-7B has 32 KV heads (no GQA): 8192 tokens need ~4 GiB of KV cache, so it gets a larger share.
# Qwen2.5-14B-AWQ is cached without refs/main, so it is loaded from its snapshot path (offline).
cd "$(dirname "$0")/.."
bash scripts/run_reader.sh olmo3_7b allenai/Olmo-3-7B-Instruct fp8 0.65 0.27 || echo "[readers2] olmo3_7b FAILED"
Q14=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-14B-Instruct-AWQ/snapshots/*/ | head -n 1)
bash scripts/run_reader.sh qwen25_14b "${Q14%/}" none 0.63 0.27 || echo "[readers2] qwen25_14b FAILED"
true
