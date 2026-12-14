#!/usr/bin/env bash
# Offline post-processing for job 70 (Qwen3-8B), runs right after it (sorts between 70_ and 72_). Frozen settings,
# no tuning: dev grid, sweep cell, all drafters, equal compute, SC-17, clean subset, blind spots.
# scripts/reader_post.py was checked on Falcon3-7B against Tables I, VI and VIII (exact match) on 2026-12-10.
cd "$(dirname "$0")/.."
[ -d runs/rd_qwen3_8b/results ] || { echo "[qwen3-post] no Qwen3-8B results"; exit 1; }
~/venvs/specpath/bin/python -m scripts.reader_post runs/rd_qwen3_8b Qwen3-8B | tee runs/reader_post_qwen3_8b.txt
true
