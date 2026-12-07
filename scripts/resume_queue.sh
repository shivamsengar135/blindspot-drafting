#!/usr/bin/env bash
# Resume the unattended queue after a pause (scripts/pause_queue.sh): remove jobs/STOP and start queue.sh detached.
# Refuses to start a second queue if one is already running.
cd "$(dirname "$0")/.."
if pgrep -f "bash queue[.]sh" > /dev/null; then echo "queue already running"; exit 0; fi
rm -f jobs/STOP
sed -i 's/\r$//' queue.sh
setsid nohup bash queue.sh >> runs/queue.log 2>&1 < /dev/null &
sleep 5
echo "[queue resumed] $(date -u)"; tail -n 2 runs/queue.log
pgrep -af "bash queue[.]sh|bash jobs/"
