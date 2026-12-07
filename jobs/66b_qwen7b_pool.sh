#!/usr/bin/env bash
# Rerun of job 66's pooled-drafter part for Qwen2.5-7B (root "runs"): make_pool failed there because that root logs
# its drafts in results_distilled/<ds>/specpath.jsonl (fixed 2026-12-05 with a fallback). run_extra skips the finished
# _self steps; extra_results.txt is moved aside so the rerun writes a clean file.
cd "$(dirname "$0")/.."
[ -f runs/extra_results.txt ] && mv runs/extra_results.txt runs/extra_results_first.txt
bash scripts/run_extra.sh runs Qwen/Qwen2.5-7B-Instruct fp8
