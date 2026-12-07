#!/bin/bash
# Block until a file exists (checked every 60 s), up to <max_minutes>; prints its tail when it appears.
# usage: scripts/wait_file.sh <path> <max_minutes>
cd "$(dirname "$0")/.."
for i in $(seq 1 ${2:-1440}); do
  if [ -s "$1" ]; then sleep 30; echo "[wait_file] $1 appeared $(date -u)"; tail -n 12 "$1"; exit 0; fi
  sleep 60
done
echo "[wait_file] timeout waiting for $1 $(date -u)"; exit 1
