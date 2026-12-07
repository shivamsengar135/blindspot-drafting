"""Leakage check: how many std (HippoRAG) questions also appear in our dev / drafter-pool / selector splits?"""
import json

from specpath.metrics import normalize


def qs(name):
    return {normalize(json.loads(l)["question"]) for l in open(f"runs/results/{name}/chainrag.jsonl", encoding="utf-8")}


for ds, std in (("2wiki", "std_2wiki_1000"), ("musique", "std_musique_1000"), ("hotpotqa", "std_hotpotqa_1000")):
    S = qs(std)
    for sp in (f"{ds}_1000", f"{ds}_300_o1000", f"{ds}_400_o1300", f"{ds}_600_o1700"):
        print(f"{std} vs {sp}: overlap {len(S & qs(sp))} of {len(S)}")
