#!/usr/bin/env bash
# OLMo-3-7B reader (32 KV heads, no GQA) with a 4.2 GiB reader KV cache.
cd "$(dirname "$0")/.."
bash scripts/run_reader_kv.sh olmo3_7b allenai/Olmo-3-7B-Instruct fp8 0.68 0.27 4.2
