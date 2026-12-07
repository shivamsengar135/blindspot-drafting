#!/usr/bin/env bash
# Granite-4.2-8B re-run with the current code. Its reader / force / std-draft scoring / choose outputs date from
# 2026-11-29, before specpath/llm.py disabled thinking mode (2026-12-02): 46-85% of its reader answers were
# truncated reasoning text and MC-CoT produced a choice for only 12-25% of questions. Old outputs are kept
# (renamed *_pre1202). The cross-family drafts (results_xfam, scored on 2026-12-03 with the current code) are reused.
cd "$(dirname "$0")/.."
R=runs/rd_granite42_8b
[ -d $R/results_pre1202 ] || mv $R/results $R/results_pre1202
[ -d $R/results_distilled_pre1202 ] || mv $R/results_distilled $R/results_distilled_pre1202
bash scripts/run_reader.sh granite42_8b ibm-granite/granite-4.2-8b fp8 || echo "[granite] std FAILED"
bash scripts/run_reader_xfam.sh $R ibm-granite/granite-4.2-8b fp8 0.55 0.30 || echo "[granite] xfam FAILED"
true
