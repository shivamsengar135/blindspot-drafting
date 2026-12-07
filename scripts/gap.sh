#!/usr/bin/env bash
cd "$(dirname "$0")/.."
pgrep -af "run_std.sh|build_index|run_eval|main.py" | grep -v pgrep | head -4
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
grep -aE '^\[' runs/run_std.log 2>/dev/null | tail -3
~/venvs/specpath/bin/python -m scripts.gap_analysis runs/results/2wiki_1000 runs/results/musique_1000 runs/results/hotpotqa_1000
