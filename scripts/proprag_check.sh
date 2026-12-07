#!/usr/bin/env bash
cd ~/baselines/PropRAG
~/.local/bin/uv pip install --python ~/venvs/specpath/bin/python python-igraph tenacity 2>&1 | tail -3
~/venvs/specpath/bin/python - <<'EOF'
import json
for ds in ["musique", "2wikimultihopqa", "hotpotqa"]:
    d = json.load(open(f"reproduce/dataset/{ds}.json"))
    c = json.load(open(f"reproduce/dataset/{ds}_corpus.json"))
    q = d[0]
    print(ds, len(d), len(c), {k: (str(v)[:80]) for k, v in q.items() if k not in ("paragraphs", "context", "supporting_facts", "question_decomposition", "evidences")})
EOF
grep -n "gritlm\|GritLM" src/proprag/embedding_model/__init__.py | head
grep -n "def main\|dataset\b\|_corpus.json\|reproduce" main.py | head -20
