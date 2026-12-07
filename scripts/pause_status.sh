#!/usr/bin/env bash
# Show queue/job state and GPU processes (read-only).
cd "$(dirname "$0")/.."
echo "== markers"; ls jobs/ | grep -E '\.(done|fail)$|STOP' | tr '\n' ' '; echo
echo "== queue.log tail"; tail -n 8 runs/queue.log
echo "== processes"; ps -eo pid,ppid,etime,cmd | grep -E 'queue.sh|jobs/|run_reader|vllm|EngineCore|python' | grep -v grep | grep -v halluc | cut -c1-200
echo "== gpu"; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
