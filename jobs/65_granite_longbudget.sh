#!/usr/bin/env bash
# Granite-4.2-8B sensitivity run with a larger reader output budget. Job 64 showed that even with thinking disabled,
# Granite writes a long "reasoning" field: 14-51% of its reader answers hit the 384-token cap, and on the
# non-truncated questions BSD - A2D is ~0 (the whole gain was repair of truncated answers).
# Here the reader / force-answer budget is 1024 tokens and MC-CoT 768. Drafts and their P(Yes) scores do not depend on
# the reader budget (1-token Yes/No scoring), so the std and xfam draft files are copied from rd_granite42_8b.
cd "$(dirname "$0")/.."
export READER_MAX_TOKENS=1024 COT_MAX_TOKENS=768
S=runs/rd_granite42_8b; R=runs/rd_granite42_8b_long
mkdir -p $R
[ -d $R/results_distilled ] || cp -r $S/results_distilled $R/results_distilled
[ -d $R/results_xfam ] || cp -r $S/results_xfam $R/results_xfam
bash scripts/run_reader.sh granite42_8b_long ibm-granite/granite-4.2-8b fp8 || echo "[granite-long] std FAILED"
bash scripts/run_reader_xfam.sh $R ibm-granite/granite-4.2-8b fp8 0.55 0.30 || echo "[granite-long] xfam FAILED"
true
