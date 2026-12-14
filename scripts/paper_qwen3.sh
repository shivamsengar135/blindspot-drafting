#!/usr/bin/env bash
# Paper numbers with the seventh reader, Qwen3-8B (2026-12-14, offline, no tuning). Outputs runs/*_7r.txt
cd "$(dirname "$0")/.."
PY=~/venvs/specpath/bin/python
RES=runs/rd_qwen3_8b/results $PY -m scripts.gate_explore "" > runs/gate_explore_qwen3_std.txt 2>&1
RES=runs/rd_qwen3_8b/results $PY -m scripts.gate_explore _xfam > runs/gate_explore_qwen3_xfam.txt 2>&1
WITH_QWEN3=only $PY -m scripts.eq_table > runs/eq_table_qwen3.txt 2>&1
WITH_QWEN3=1 $PY -m scripts.offline_analyses > runs/offline_analyses_7r.txt 2>&1
$PY -m scripts.xfam_interaction Qwen3-8B > runs/xfam_interaction_qwen3.txt 2>&1
WITH_QWEN3=1 $PY -m scripts.fullev_extra > runs/fullev_extra_7r.txt 2>&1
echo done
