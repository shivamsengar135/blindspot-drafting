"""Linguistic error analysis sample (2026-12-07): 33 random Qwen2.5-7B reader errors (greedy EM = 0) per test set
(seed 0), with question, gold, reader answer, the 4 cross-family drafts and the SC-5 + BSD answer.
Writes runs/error_sample.jsonl; labels are added by hand in runs/error_labels.tsv. Usage: python -m scripts.error_sample"""
import json
import random

from scripts import gate_explore as G
from scripts.controls_offline import load
from scripts.hybrid_explore import hybrid
from specpath.metrics import em

W = (1, 1, 1, 1.5)
out = open("runs/error_sample.jsonl", "w", encoding="utf-8")
for n in G.TEST:
    x, s4 = load("Qwen2.5-7B", n)
    qs = {r["id"]: r["question"] for r in map(json.loads, open(f"runs/results/{n}/chainrag.jsonl", encoding="utf-8"))}
    err = [i for i in x if i in s4 and not em(x[i][0]["reader"], x[i][0]["gold"])]
    for i in random.Random(0).sample(sorted(err), 33):
        c, f, d = x[i]
        h = hybrid(c, f, d, s4[i], *W)
        out.write(json.dumps({"set": n, "id": i, "q": qs.get(i, ""), "gold": c["gold"], "reader": c["reader"],
                              "drafts": [a["answer"] for a in d], "hybrid": h, "fixed": em(h, c["gold"])},
                             ensure_ascii=False) + "\n")
print("wrote runs/error_sample.jsonl")
