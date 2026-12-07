#!/usr/bin/env bash
# Make the AWS Bedrock imports optional (we use a local OpenAI-compatible vLLM server; behaviour unchanged).
F=~/baselines/HippoRAG/src/hipporag/llm/__init__.py
grep -q "BEDROCK_OPTIONAL" $F && { echo already patched; exit 0; }
cp $F $F.orig
python3 - "$F" <<'EOF'
import sys
p = sys.argv[1]; s = open(p).read()
s = s.replace("from .bedrock_llm import BedrockLLM\nfrom .bedrock_mantle import BedrockMantleLLM\n",
"try:  # BEDROCK_OPTIONAL\n    from .bedrock_llm import BedrockLLM\n    from .bedrock_mantle import BedrockMantleLLM\nexcept ImportError:\n    BedrockLLM = BedrockMantleLLM = None\n")
open(p, "w").write(s)
EOF
echo patched
bash scripts/hippo_import.sh
