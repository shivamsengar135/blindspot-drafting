#!/usr/bin/env bash
# Official PropRAG, same local Qwen2.5-7B FP8 reader/extractor, Contriever.
cd "$(dirname "$0")/.."
bash run_proprag.sh
ls runs/proprag_*.done
