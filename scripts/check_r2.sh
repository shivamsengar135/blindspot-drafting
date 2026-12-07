#!/usr/bin/env bash
# Which second-family readers are cached, and does their chat template accept a system message?
ls ~/.cache/huggingface/hub | grep -iE 'mistral|olmo'
~/venvs/specpath/bin/python - <<'EOF'
import os
os.environ["HF_HUB_OFFLINE"] = "1"
from transformers import AutoTokenizer
for m in ["mistralai/Mistral-7B-Instruct-v0.3", "allenai/Olmo-3-7B-Instruct", "allenai/OLMo-3-7B-Instruct"]:
    try:
        t = AutoTokenizer.from_pretrained(m)
        s = t.apply_chat_template([{"role": "system", "content": "SYS"}, {"role": "user", "content": "Q"}], tokenize=False, add_generation_prompt=True)
        print(m, "OK", repr(s[:200]))
    except Exception as e:
        print(m, "FAIL", type(e).__name__, str(e)[:150])
EOF
