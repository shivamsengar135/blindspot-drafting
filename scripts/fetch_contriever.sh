#!/usr/bin/env bash
# Complete the facebook/contriever cache (only weights + vocab were cached; HippoRAG/PropRAG also need config/tokenizer).
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
~/venvs/specpath/bin/python - <<'EOF'
from huggingface_hub import hf_hub_download
for f in ["config.json", "tokenizer_config.json", "special_tokens_map.json"]:
    try:
        print(hf_hub_download("facebook/contriever", f))
    except Exception as e:
        print("skip", f, type(e).__name__, str(e)[:100])
EOF
HF_HUB_OFFLINE=1 ~/venvs/specpath/bin/python -c "from transformers import AutoTokenizer, AutoModel; AutoTokenizer.from_pretrained('facebook/contriever'); AutoModel.from_pretrained('facebook/contriever'); print('contriever loads offline')"
