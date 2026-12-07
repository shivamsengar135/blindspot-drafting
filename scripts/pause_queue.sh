#!/usr/bin/env bash
# Pause the unattended queue now (user request, e.g. before a PC restart): create jobs/STOP, stop queue.sh, the
# running job script and its python/vLLM children. Finished datasets are kept; jobs skip them when resumed.
cd "$(dirname "$0")/.."
touch jobs/STOP
# parents first (queue, job scripts, run_* helpers) so no loop can launch the next step, then the workers
for pat in "bash queue[.]sh" "bash jobs/[0-9][0-9A-Za-z_]*[.]sh" "bash scripts/run_[a-z_]*[.]sh" \
           "scripts[.]self_samples" "scripts[.]choose" "scripts[.]make_" "[V]LLM::EngineCore" "[v]llm" \
           "venvs/specpath/bin/python"; do
  pgrep -f "$pat" | grep -vx $$ | xargs -r kill 2>/dev/null
  sleep 1
done
sleep 10
echo "[queue paused for PC restart] $(date -u)" >> runs/queue.log
echo "still running:"; pgrep -af "queue[.]sh|scripts[.]|[v]llm" || echo "  nothing"
nvidia-smi --query-gpu=memory.used --format=csv,noheader
