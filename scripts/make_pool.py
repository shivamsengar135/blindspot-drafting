"""Pooled drafter: merge the standard (Qwen2.5-3B) and cross-family (SmolLM3-3B) drafts of one reader into
<root>/results_pool/<ds>/specpath_nofallback.jsonl (8 drafts per question, each keeps its own reader P(Yes) score).
No GPU. Usage: python -m scripts.make_pool <root e.g. runs/r2>"""
import json
import os
import sys

DS = ["2wiki_300_o1000", "musique_300_o1000", "hotpotqa_300_o1000", "2wiki_1000", "musique_1000", "hotpotqa_1000"]
root = sys.argv[1].rstrip("/")
L = lambda p: {json.loads(l)["id"]: json.loads(l) for l in open(p, encoding="utf-8")}
for ds in DS:
    p = f"{root}/results_distilled/{ds}/specpath_nofallback.jsonl"
    a = L(p if os.path.exists(p) else f"{root}/results_distilled/{ds}/specpath.jsonl")  # Qwen-7B root: same logged drafts
    b = L(f"{root}/results_xfam/{ds}/specpath_nofallback.jsonl")
    os.makedirs(f"{root}/results_pool/{ds}", exist_ok=True)
    with open(f"{root}/results_pool/{ds}/specpath_nofallback.jsonl", "w", encoding="utf-8") as f:
        for i, r in a.items():
            d = [dict(x, drafter="std") for x in r.get("drafts", [])] + \
                [dict(x, drafter="xfam") for x in b.get(i, {}).get("drafts", [])]
            f.write(json.dumps({"id": i, "drafts": d}, ensure_ascii=False) + "\n")
    print(f"{root} {ds}: pooled {len(a)} questions")
