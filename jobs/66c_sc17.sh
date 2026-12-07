#!/usr/bin/env bash
# Improvement loop (2026-12-05): self-consistency saturation curve with 16 reader samples (SC-17), dev + test,
# for the readers where BSD's margin over SC-5 is in question (Qwen-7B, Qwen-14B) plus Mistral for contrast.
# BSD costs more 7B tokens than SC-5 (cost_table), so SC with many more samples is the fair high-budget rival.
# Runs before job 67 on purpose (equal compute matters more than the dense-retriever / LightRAG extras).
cd "$(dirname "$0")/.."
PY=~/venvs/specpath/bin/python
Q14=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-14B-Instruct-AWQ/snapshots/*/ | head -n 1)
run() {  # root model quant
  export RES=$1/results READER=$2 READER_QUANT=$3
  for N in 2wiki_300_o1000 musique_300_o1000 hotpotqa_300_o1000 2wiki_1000 musique_1000 hotpotqa_1000; do
    [ -f $1/results_self16/$N/specpath_nofallback.jsonl ] || \
      $PY -m scripts.self_samples --name $N --n 16 --tag _self16 2>&1 | tr '\r' '\n' | grep -E "self-samples|Error|Traceback"
  done
}
run runs Qwen/Qwen2.5-7B-Instruct fp8 || echo "[sc17] qwen7b FAILED"
run runs/rd_qwen25_14b "${Q14%/}" none || echo "[sc17] qwen14b FAILED"
run runs/r2 mistralai/Mistral-7B-Instruct-v0.3 fp8 || echo "[sc17] mistral FAILED"
true
