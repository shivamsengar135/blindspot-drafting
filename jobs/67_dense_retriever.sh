#!/usr/bin/env bash
# TKDE revision: retriever robustness. BSD on plain dense retrieval (top-5 passages) for three readers of
# different strength/family (Mistral-7B, Falcon3-7B, Qwen2.5-7B). See scripts/run_dense.sh.
cd "$(dirname "$0")/.."
bash scripts/run_dense.sh runs/r2 mistralai/Mistral-7B-Instruct-v0.3 fp8 || echo "[dense] mistral FAILED"
bash scripts/run_dense.sh runs/rd_falcon3_7b tiiuae/Falcon3-7B-Instruct fp8 || echo "[dense] falcon FAILED"
bash scripts/run_dense.sh runs Qwen/Qwen2.5-7B-Instruct fp8 || echo "[dense] qwen7b FAILED"
true
