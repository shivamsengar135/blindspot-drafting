#!/usr/bin/env bash
# TASLP (2026-12-08): a newer reader generation. Qwen3-8B (ungated; thinking disabled through the chat template, as
# for every hybrid model) gets the full suite, dev + test, under the FROZEN rule (no re-tuning):
#  standard drafter + MC-CoT (run_reader.sh), cross-family drafter (run_reader_xfam.sh), pooled drafter and
#  4 reader samples for SC-5 / self-drafting (run_extra.sh), 16 samples for SC-17, full-evidence drafts + choose.
# If >5% of reader outputs are truncated at 384 tokens, the truncation check in the paper applies (report clean gain).
cd "$(dirname "$0")/.."
PY=~/venvs/specpath/bin/python
F='Error|Traceback'
export HF_HUB_DISABLE_XET=1
M=Qwen/Qwen3-8B; R=runs/rd_qwen3_8b
# Prefetched on 12-08 (WSL 3.0.5's DNS proxy was down): use the complete cached snapshot first, download only if missing.
DL="from huggingface_hub import snapshot_download as s; print(s('$M', allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja']))"
~/venvs/specpath/bin/python -c "$DL" \
  || HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 ~/venvs/specpath/bin/python -c "$DL" \
  || { echo "[qwen3] download FAILED"; exit 1; }
bash scripts/run_reader.sh qwen3_8b $M fp8 0.55 0.30 || { echo "[qwen3] std FAILED"; exit 1; }
bash scripts/run_reader_xfam.sh $R $M fp8 0.55 0.30 || echo "[qwen3] xfam FAILED"
bash scripts/run_extra.sh $R $M fp8 || echo "[qwen3] extra FAILED"
export RES=$R/results READER=$M READER_QUANT=fp8
for N in 2wiki_300_o1000 musique_300_o1000 hotpotqa_300_o1000 2wiki_1000 musique_1000 hotpotqa_1000; do
  [ -f $R/results_self16/$N/specpath_nofallback.jsonl ] || \
    $PY -m scripts.self_samples --name $N --n 16 --tag _self16 2>&1 | tr '\r' '\n' | grep -E "self-samples|$F"
  [ -f $R/results_fullev/$N/specpath_nofallback.jsonl ] || \
    $PY -m scripts.fullev_drafts --name $N --vm 0.55 --dm 0.30 2>&1 | tr '\r' '\n' | grep -E "full-evidence|$F"
  [ -f $RES/$N/choose_fullev.jsonl ] || $PY -m scripts.choose --name $N \
    --drafts $R/results_fullev/$N/specpath_nofallback.jsonl --tag _fullev 2>&1 | tr '\r' '\n' | grep -E "wrote|$F"
done
$PY -m scripts.truncation_check 2>&1 | tail -n 20
true
