#!/usr/bin/env bash
cd "$(dirname "$0")/.."
date; pgrep -af "halluc" | grep -v pgrep | head -3
nvidia-smi --query-gpu=memory.used --format=csv,noheader
~/venvs/specpath/bin/python - <<'EOF'
import json, random
for d in ["runs/results/2wiki_1000", "runs/results/musique_1000"]:
    ret = {json.loads(l)["id"]: json.loads(l) for l in open(f"{d}/retrieval.jsonl")}
    rows = [json.loads(l) for l in open(f"{d}/chainrag.jsonl")]
    bad = [r for r in rows if ret[r["id"]]["chain_evidence"] and not r["em"] and not r["acc"] and r["f1"] < 0.5]
    random.Random(0).shuffle(bad)
    print("=====", d, len(bad))
    for r in bad[:10]:
        print(f"[{ret[r['id']].get('type')}] Q: {r['question']}\n   gold: {r['gold'][:2]} | pred: {r['pred']}")
EOF
