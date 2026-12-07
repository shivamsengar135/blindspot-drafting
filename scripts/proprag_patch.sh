#!/usr/bin/env bash
# PropRAG reads openrouter_api_key.txt (shipped empty) and passes "" to the OpenAI client, which then refuses.
# Patch: fall back to $OPENAI_API_KEY when the file is empty. The key file itself is NOT touched.
F=~/baselines/PropRAG/src/proprag/utils/config_utils.py
grep -q "ENV_KEY_FALLBACK" $F && { echo already patched; exit 0; }
cp $F $F.orig
python3 - "$F" <<'EOF'
import sys
p = sys.argv[1]; s = open(p).read()
old = "            self.api_key = f.read().strip()\n"
new = "            self.api_key = f.read().strip() or os.getenv('OPENAI_API_KEY')  # ENV_KEY_FALLBACK\n"
assert old in s
open(p, "w").write(s.replace(old, new, 1))
EOF
grep -n "ENV_KEY_FALLBACK" $F
