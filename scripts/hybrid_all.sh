#!/usr/bin/env bash
# SC+BSD hybrid (scripts.hybrid_explore) for each drafter tag given (std = ""), over the reader roots in $ROOTS.
cd "$(dirname "$0")/.."
ROOTS=${ROOTS:-"runs/results runs/r2/results runs/rd_falcon3_7b/results runs/rd_olmo3_7b/results"}
for t in "$@"; do
  [ "$t" = std ] && t=""
  echo "== HTAG=${t:-std} ROOTS=$ROOTS"
  HTAG=$t ~/venvs/specpath/bin/python -m scripts.hybrid_explore $ROOTS 2>&1 | grep -E 'DEV|test|Error|Traceback'
done
