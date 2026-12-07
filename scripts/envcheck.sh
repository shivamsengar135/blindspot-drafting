#!/usr/bin/env bash
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
pgrep -af "venvs/halluc/bin/python" | head -3
~/venvs/specpath/bin/python -c "
import importlib
for m in ['peft','trl','bitsandbytes','accelerate','datasets','torch','transformers']:
    try:
        x=importlib.import_module(m); print(m, getattr(x,'__version__','?'))
    except Exception as e: print(m, 'MISSING', type(e).__name__)
"
ls ~/.cache/huggingface/hub | head -40
df -h /mnt/c ~ | tail -2
