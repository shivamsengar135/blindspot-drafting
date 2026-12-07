#!/usr/bin/env bash
# PropRAG ours_hotpotqa after the str-cast fix (OpenIE calls are cached), then copy its predictions.
cd "$(dirname "$0")/.."
bash scripts/baseline_patch6.sh
bash jobs/43_proprag_preds.sh
