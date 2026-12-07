#!/usr/bin/env bash
# Override diagnostics (scripts/diag_granite.py) for every reader root, std vs xfam drafter.
cd "$(dirname "$0")/.."
for r in runs/rd_granite42_8b/results runs/r2/results runs/rd_olmo3_7b/results runs/rd_falcon3_7b/results runs/results runs/rd_qwen25_14b/results; do
  echo "== $r"
  ~/venvs/specpath/bin/python -m scripts.diag_granite "$r" 2>&1 | tail -n 6
done
