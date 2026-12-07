#!/usr/bin/env bash
# Reader sweep with the same distilled 3B drafter and the global selection rule (fixed beforehand).
# A failing reader (e.g. unsupported architecture) is logged and skipped; the rest still run.
cd "$(dirname "$0")/.."
bash scripts/run_reader.sh olmo3_7b allenai/Olmo-3-7B-Instruct fp8 || echo "[readers] olmo3_7b FAILED"
bash scripts/run_reader.sh falcon3_7b tiiuae/Falcon3-7B-Instruct fp8 || echo "[readers] falcon3_7b FAILED"
bash scripts/run_reader.sh granite42_8b ibm-granite/granite-4.2-8b fp8 || echo "[readers] granite42_8b FAILED"
bash scripts/run_reader.sh qwen25_14b Qwen/Qwen2.5-14B-Instruct-AWQ none 0.63 0.27 || echo "[readers] qwen25_14b FAILED"
true
