#!/usr/bin/env bash
# Block until jobs/<name>.done or .fail exists (or a timeout in minutes), then print the job's log tail.
cd "$(dirname "$0")/.."
J=$1; T=${2:-600}
for i in $(seq 1 $((T * 2))); do
  [ -f jobs/$J.done ] || [ -f jobs/$J.fail ] && break
  sleep 30
done
ls jobs/$J.done jobs/$J.fail 2>/dev/null
tail -40 runs/jobs/$J.log 2>/dev/null
