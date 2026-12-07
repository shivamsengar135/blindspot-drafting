#!/usr/bin/env bash
# Stop only our own phase-2 orchestrator and its children (never the user's halluc jobs).
for p in $(pgrep -f "bash run_std.sh"); do pkill -TERM -P $p; kill $p; done
sleep 5
pkill -f "scripts.build_index --dataset std_" || true
sleep 10
pgrep -af "run_std|build_index|run_eval" | grep -v pgrep || echo "stopped"
nvidia-smi --query-gpu=memory.used --format=csv,noheader
