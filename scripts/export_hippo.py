"""Export our test splits (same questions + same corpus as our method) in HippoRAG/PropRAG dataset format, so the
baselines are compared on identical data (the official std sets overlap our training splits).
Writes <repo>/reproduce/dataset/ours_<ds>.json and ours_<ds>_corpus.json.
Usage: python -m scripts.export_hippo ~/baselines/HippoRAG/reproduce/dataset"""
import json
import os
import sys

from specpath.index import load_index

out = os.path.expanduser(sys.argv[1])
for ds in ("2wiki", "musique", "hotpotqa"):
    questions, corpus, _ = load_index(f"runs/index/{ds}_1000")
    qs = [{"id": q["id"], "question": q["question"], "answer": q["answers"][0], "answer_aliases": q["answers"][1:]}
          for q in questions]
    docs = [{"title": c["title"], "text": c["text"]} for c in corpus]
    json.dump(qs, open(f"{out}/ours_{ds}.json", "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(docs, open(f"{out}/ours_{ds}_corpus.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"ours_{ds}: {len(qs)} questions, {len(docs)} passages -> {out}")
