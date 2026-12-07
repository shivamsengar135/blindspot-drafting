#!/usr/bin/env bash
# Interaction test for blind-spot overlap: the cross-family drafter with the second Qwen reader (Qwen2.5-14B,
# where the same-family drafter gave no gain) and with a non-Qwen reader (Mistral-7B, where it already helped).
# Overlap predicts: large improvement for Qwen-14B, little change for Mistral.
cd "$(dirname "$0")/.."
Q14=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-14B-Instruct-AWQ/snapshots/*/ | head -n 1)
bash scripts/run_reader_xfam.sh runs/rd_qwen25_14b "${Q14%/}" none 0.63 0.27 || echo "[xfam] qwen14b FAILED"
bash scripts/run_reader_xfam.sh runs/r2 mistralai/Mistral-7B-Instruct-v0.3 fp8 0.55 0.30 || echo "[xfam] mistral FAILED"
true
