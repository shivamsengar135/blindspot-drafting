#!/usr/bin/env bash
# Read-only summary of results produced before the pause.
cd "$(dirname "$0")/.."
for f in runs/readers_*.txt; do echo "===== $f"; grep -vE '^\s*$' "$f" | tail -n 40; done
echo "===== readers job log"; grep -E 'FAILED|Error|error' runs/jobs/39_readers*.log | tail -n 15
echo "===== hipporag logs"; ls -la runs/hipporag_* 2>/dev/null
for f in runs/hipporag_ours_*.log; do echo "--- $f"; grep -iE "ExactMatch|F1|Recall|exit|Error" "$f" | tail -n 6; done
echo "===== proprag job log"; tail -n 40 runs/jobs/40_proprag*.log
