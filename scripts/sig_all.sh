#!/usr/bin/env bash
cd "$(dirname "$0")/.."
PY=~/venvs/specpath/bin/python
D="runs/results/2wiki_1000 runs/results/musique_1000 runs/results/hotpotqa_1000"
$PY -m scripts.significance chainrag pathrag $D
$PY -m scripts.significance chainrag naive $D
$PY -m scripts.significance specpath chainrag $D
