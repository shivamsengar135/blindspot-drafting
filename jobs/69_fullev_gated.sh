#!/usr/bin/env bash
# TASLP (2026-12-08): does the GATED BSD rule also work with full-evidence drafts? Job 67b showed that in the vote,
# four sampled drafts of the same 3B drafter that read the full evidence do as well as subset drafts. Here the same
# full-evidence drafts go through the MC-CoT choice (tag _fullev) and the frozen gate, for all six readers, dev + test.
#  (A) full-evidence drafts for the three readers job 67b did not cover (Falcon, OLMo, Granite-long)
#  (B) MC-CoT choose with those drafts for all six readers
# Analysis afterwards: scripts/fullev_gated.py (offline).
cd "$(dirname "$0")/.."
PY=~/venvs/specpath/bin/python
F='Error|Traceback'
Q14=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-14B-Instruct-AWQ/snapshots/*/ | head -n 1)
SETS="2wiki_300_o1000 musique_300_o1000 hotpotqa_300_o1000 2wiki_1000 musique_1000 hotpotqa_1000"
drafts() {  # root model quant vm dm kv
  export RES=$1/results READER=$2 READER_QUANT=$3
  for N in $SETS; do
    [ -f $1/results_fullev/$N/specpath_nofallback.jsonl ] || \
      $PY -m scripts.fullev_drafts --name $N --vm $4 --dm $5 --kv $6 2>&1 | tr '\r' '\n' | grep -E "full-evidence|$F"
  done
}
choose() {  # root model quant
  export RES=$1/results READER=$2 READER_QUANT=$3
  for N in $SETS; do
    echo "[fullev-choose $1] $N $(date)"
    [ -f $RES/$N/choose_fullev.jsonl ] || $PY -m scripts.choose --name $N \
      --drafts $1/results_fullev/$N/specpath_nofallback.jsonl --tag _fullev 2>&1 | tr '\r' '\n' | grep -E "wrote|questions have|$F"
  done
}
drafts runs/rd_falcon3_7b tiiuae/Falcon3-7B-Instruct fp8 0.55 0.30 2.5 || echo "[fullev] falcon drafts FAILED"
drafts runs/rd_olmo3_7b allenai/Olmo-3-7B-Instruct fp8 0.65 0.27 4.2 || echo "[fullev] olmo drafts FAILED"
READER_MAX_TOKENS=1024 drafts runs/rd_granite42_8b_long ibm-granite/granite-4.2-8b fp8 0.55 0.30 2.5 || echo "[fullev] granite drafts FAILED"
choose runs/r2 mistralai/Mistral-7B-Instruct-v0.3 fp8 || echo "[fullev] mistral choose FAILED"
choose runs Qwen/Qwen2.5-7B-Instruct fp8 || echo "[fullev] qwen7b choose FAILED"
choose runs/rd_qwen25_14b "${Q14%/}" none || echo "[fullev] qwen14b choose FAILED"
choose runs/rd_falcon3_7b tiiuae/Falcon3-7B-Instruct fp8 || echo "[fullev] falcon choose FAILED"
choose runs/rd_olmo3_7b allenai/Olmo-3-7B-Instruct fp8 || echo "[fullev] olmo choose FAILED"
READER_MAX_TOKENS=1024 COT_MAX_TOKENS=768 choose runs/rd_granite42_8b_long ibm-granite/granite-4.2-8b fp8 || echo "[fullev] granite choose FAILED"
$PY -m scripts.fullev_gated | tee runs/fullev_gated.txt
true
