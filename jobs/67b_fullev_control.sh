#!/usr/bin/env bash
# Reviewer control (2026-12-07, TASLP): is SC-5 + BSD "just ensembling"? Same 3B cross-family drafter, same number of
# drafts, but each draft reads the FULL evidence (diversity from sampling, not from evidence subsets).
# Readers: Qwen-7B, Qwen-14B, Mistral (the three with SC-17). Dev + test. Runs before LightRAG (68) on purpose.
cd "$(dirname "$0")/.."
PY=~/venvs/specpath/bin/python
Q14=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-14B-Instruct-AWQ/snapshots/*/ | head -n 1)
run() {  # root model quant vm dm
  export RES=$1/results READER=$2 READER_QUANT=$3
  for N in 2wiki_300_o1000 musique_300_o1000 hotpotqa_300_o1000 2wiki_1000 musique_1000 hotpotqa_1000; do
    [ -f $1/results_fullev/$N/specpath_nofallback.jsonl ] || \
      $PY -m scripts.fullev_drafts --name $N --vm $4 --dm $5 2>&1 | tr '\r' '\n' | grep -E "full-evidence|Error|Traceback"
  done
}
run runs Qwen/Qwen2.5-7B-Instruct fp8 0.55 0.30 || echo "[fullev] qwen7b FAILED"
run runs/r2 mistralai/Mistral-7B-Instruct-v0.3 fp8 0.55 0.30 || echo "[fullev] mistral FAILED"
run runs/rd_qwen25_14b "${Q14%/}" none 0.63 0.27 || echo "[fullev] qwen14b FAILED"
true
