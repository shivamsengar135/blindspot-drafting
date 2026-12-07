#!/usr/bin/env bash
cd ~/baselines/HippoRAG
timeout 300 ~/venvs/specpath/bin/python -c "from src.hipporag.HippoRAG import HippoRAG; print('hipporag import ok')" 2>&1 | tail -4
