#!/usr/bin/env bash
# Fetch code for the closest prior work: PropRAG (EMNLP 2025) and ChainRAG (Zhu et al. 2025).
mkdir -p ~/baselines && cd ~/baselines
ls
[ -d PropRAG ] || timeout 600 git clone --depth 1 https://github.com/ReLink-Inc/PropRAG.git || echo "[fail] PropRAG clone"
ls PropRAG 2>/dev/null | head -30
du -sh PropRAG 2>/dev/null
