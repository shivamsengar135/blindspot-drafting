#!/usr/bin/env bash
# TKDE revision (2026-12-05): pooled drafter (std + xfam drafts) and the equal-compute self-drafting /
# self-consistency baseline, for all six readers, dev + test. See scripts/run_extra.sh.
cd "$(dirname "$0")/.."
Q14=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-14B-Instruct-AWQ/snapshots/*/ | head -n 1)
bash scripts/run_extra.sh runs/r2 mistralai/Mistral-7B-Instruct-v0.3 fp8 || echo "[extra] mistral FAILED"
bash scripts/run_extra.sh runs Qwen/Qwen2.5-7B-Instruct fp8 || echo "[extra] qwen7b FAILED"
bash scripts/run_extra.sh runs/rd_falcon3_7b tiiuae/Falcon3-7B-Instruct fp8 || echo "[extra] falcon FAILED"
bash scripts/run_extra.sh runs/rd_olmo3_7b allenai/Olmo-3-7B-Instruct fp8 || echo "[extra] olmo FAILED"
READER_MAX_TOKENS=1024 COT_MAX_TOKENS=768 bash scripts/run_extra.sh runs/rd_granite42_8b_long ibm-granite/granite-4.2-8b fp8 || echo "[extra] granite FAILED"
bash scripts/run_extra.sh runs/rd_qwen25_14b "${Q14%/}" none || echo "[extra] qwen14b FAILED"
true
