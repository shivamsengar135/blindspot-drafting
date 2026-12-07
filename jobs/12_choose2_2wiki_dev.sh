#!/usr/bin/env bash
cd "$(dirname "$0")/.."
PY=~/venvs/specpath/bin/python
$PY -m scripts.choose2 --name 2wiki_300_o1000 2>&1 | tr '\r' '\n' | grep -vE 'it/s|s/it|%\|' | grep -vE '^\s*$' | tail -5
$PY -m scripts.choose2_eval 2wiki_300_o1000 | tee runs/choose2_2wiki_dev.txt
