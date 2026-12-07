#!/usr/bin/env bash
# Equal-compute comparison (dev + test) for every reader root given (default: all six). No GPU.
cd "$(dirname "$0")/.."
R=${@:-runs/r2/results runs/results runs/rd_falcon3_7b/results runs/rd_olmo3_7b/results runs/rd_granite42_8b_long/results runs/rd_qwen25_14b/results}
for r in $R; do for s in dev test; do echo "== $r $s"; ~/venvs/specpath/bin/python -m scripts.equal_compute $r $s; done; done
