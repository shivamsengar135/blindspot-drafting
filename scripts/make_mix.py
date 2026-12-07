"""Fallback variant (only if BSD loses to equal compute): mixed candidates = the standard 3B drafts + the reader's own
4 samples (from scripts.self_samples), written to <root>/results_mix/<ds>/specpath_nofallback.jsonl so that
scripts.choose --tag _mix and scripts.gate_explore _mix can run unchanged. Each entry keeps its origin in 'drafter'.
No GPU. Usage: python -m scripts.make_mix <root e.g. runs/rd_qwen25_14b>"""
import json
import os
import sys

DS = ["2wiki_300_o1000", "musique_300_o1000", "hotpotqa_300_o1000", "2wiki_1000", "musique_1000", "hotpotqa_1000"]
root = sys.argv[1].rstrip("/")
L = lambda p: {json.loads(l)["id"]: json.loads(l) for l in open(p, encoding="utf-8")}
for ds in DS:
    p = f"{root}/results_distilled/{ds}/specpath_nofallback.jsonl"
    a = L(p if os.path.exists(p) else f"{root}/results_distilled/{ds}/specpath.jsonl")  # Qwen-7B root: same logged drafts
    b = L(f"{root}/results_self/{ds}/specpath_nofallback.jsonl")
    os.makedirs(f"{root}/results_mix/{ds}", exist_ok=True)
    with open(f"{root}/results_mix/{ds}/specpath_nofallback.jsonl", "w", encoding="utf-8") as f:
        for i, r in a.items():
            d = [dict(x, drafter="std") for x in r.get("drafts", [])] + \
                [dict(x, drafter="self") for x in b.get(i, {}).get("drafts", [])]
            f.write(json.dumps({"id": i, "drafts": d}, ensure_ascii=False) + "\n")
    print(f"{root} {ds}: mixed {len(a)} questions")
