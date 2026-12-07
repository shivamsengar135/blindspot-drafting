"""Diagnosis (DEV only): where does the SC+BSD-xfam hybrid fail to beat SC-5 on HotpotQA? Breakdown by HotpotQA
question type (bridge / comparison) and by yes/no gold answers, per reader. Usage: python -m scripts.hotpot_types"""
import json

import scripts.hybrid_explore as H
from scripts import gate_explore as G
from specpath.metrics import em, normalize

H.TAG = "_xfam"
W = (1, 1, 1, 1.5)
READERS = {"Qwen-7B": "runs/results", "Mistral": "runs/r2/results", "Falcon": "runs/rd_falcon3_7b/results",
           "OLMo": "runs/rd_olmo3_7b/results", "Granite": "runs/rd_granite42_8b_long/results",
           "Qwen-14B": "runs/rd_qwen25_14b/results"}
DS = "hotpotqa_300_o1000"
QT = {json.loads(l)["id"]: json.loads(l).get("type", "?") for l in open(f"runs/index/{DS}/questions.jsonl", encoding="utf-8")}
for name, root in READERS.items():
    X = H.joined(root, [DS])
    groups = {}
    for x in X:
        c = x[0]
        yn = "yes/no" if normalize(c["gold"] if isinstance(c["gold"], str) else c["gold"][0]) in ("yes", "no") else "entity"
        for key in (QT.get(c["id"], "?"), yn):
            groups.setdefault(key, []).append(x)
    parts = []
    for key, xs in sorted(groups.items()):
        s5 = sum(em(H.scm(*x, 4), x[0]["gold"]) for x in xs)
        hy = sum(em(H.hybrid(*x, *W), x[0]["gold"]) for x in xs)
        parts.append(f"{key} n={len(xs)} SC5 {s5:.0f} hyb {hy:.0f} ({hy - s5:+.0f})")
    print(f"{name:9s}: " + " | ".join(parts))
