#!/usr/bin/env bash
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
~/venvs/specpath/bin/python -m scripts.overlap
