#!/usr/bin/env bash
# New-method exploration: 7B chooses among {reader, forced, distilled drafts} on 2Wiki dev.
cd "$(dirname "$0")/.."
PY=~/venvs/specpath/bin/python
$PY -m scripts.choose --name 2wiki_300_o1000 2>&1 | tr '\r' '\n' | grep -vE 'it/s|s/it|%\|'
$PY -m scripts.choose_eval 2wiki_300_o1000 | tee runs/choose_2wiki_dev.txt
