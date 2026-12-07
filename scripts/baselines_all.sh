#!/usr/bin/env bash
# Full baseline table for both drafters.
cd "$(dirname "$0")/.."
PY=~/venvs/specpath/bin/python
echo "== std drafter"; $PY -m scripts.compare_baselines ''
echo "== comp drafter"; $PY -m scripts.compare_baselines _comp
