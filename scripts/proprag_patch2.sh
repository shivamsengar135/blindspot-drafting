#!/usr/bin/env bash
# PropRAG main.py asserts gold paragraphs; our exported test splits (ours_*) have none -> skip retrieval eval for them.
cd ~/baselines/PropRAG
cp -n main.py main.py.orig
grep -q OURS_NO_GOLD_DOCS main.py || sed -i "s/    if dataset_name in \['lveval', 'narrativeqa_dev_10_doc'\]:/    if dataset_name in ['lveval', 'narrativeqa_dev_10_doc'] or dataset_name.startswith('ours_'):  # OURS_NO_GOLD_DOCS/" main.py
sed -n 122,123p main.py
~/venvs/specpath/bin/python -m py_compile main.py && echo ok
