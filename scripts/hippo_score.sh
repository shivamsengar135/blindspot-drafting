#!/usr/bin/env bash
# Find HippoRAG output files for a dataset and print any metrics stored in them.
DS=${1:-ours_2wiki}
cd ~/baselines/HippoRAG
grep -ilE "exactmatch|ExactMatch|f1" logs/* outputs_qwen7b*${DS}*/*.log 2>/dev/null | head
find . -path "*${DS}*" -newer main.py -type f \( -name "*.json" -o -name "*.jsonl" -o -name "*.log" -o -name "*.txt" \) -size -50M 2>/dev/null | grep -v openie | head -n 20
grep -rhoE '"?(ExactMatch|F1|exact_match|f1)"?[^,}]{0,20}' outputs_qwen7b*${DS}* 2>/dev/null | head
