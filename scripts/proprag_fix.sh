#!/usr/bin/env bash
~/.local/bin/uv pip install --python ~/venvs/specpath/bin/python --no-deps gritlm 2>&1 | tail -2
cd ~/baselines/PropRAG
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ~/venvs/specpath/bin/python -c "from src.proprag.PropRAG import PropRAG; print('import ok')" 2>&1 | tail -5
