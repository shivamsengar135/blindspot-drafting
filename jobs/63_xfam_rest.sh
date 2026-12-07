#!/usr/bin/env bash
# Complete the cross-family (SmolLM3-3B) drafter sweep over the remaining three readers, so the
# drafter swap is reported for all six readers under the frozen global rule.
cd "$(dirname "$0")/.."
bash scripts/run_reader_xfam.sh runs/rd_falcon3_7b tiiuae/Falcon3-7B-Instruct fp8 0.55 0.30 || echo "[xfam] falcon FAILED"
bash scripts/run_reader_xfam.sh runs/rd_granite42_8b ibm-granite/granite-4.2-8b fp8 0.55 0.30 || echo "[xfam] granite FAILED"
bash scripts/run_reader_xfam.sh runs/rd_olmo3_7b allenai/Olmo-3-7B-Instruct fp8 0.68 0.27 4.2 || echo "[xfam] olmo FAILED"
true
