"""Error analysis for BSD-Gate (added 2026-12-24): on the same 99 hand-labelled Qwen2.5-7B reader errors
(runs/error_sample.jsonl + runs/error_labels.tsv), how many the frozen gate (k, j) = (1, 0) fixes, per error type,
with standard drafts (_comp, the reported BSD-Gate), cross-family subset drafts (_xfam) and full-evidence drafts
(_fullev). No new labels, no tuning.
Usage: python -m scripts.error_stats_gate > runs/error_stats_gate.txt"""
import json
from collections import Counter

from scripts import gate_explore as G
from specpath.metrics import em

rows = [json.loads(l) for l in open("runs/error_sample.jsonl", encoding="utf-8")]
lab = dict(l.strip().split("\t") for l in list(open("runs/error_labels.tsv", encoding="utf-8"))[1:] if l.strip())
NAME = {"S": "surface/granularity mismatch", "A": "abstention", "B": "wrong bridge entity or relation",
        "T": "answer-type error", "C": "comparison / yes-no", "V": "wrong date or number", "G": "questionable gold",
        "O": "malformed output"}
TAGS = ["_comp", "_xfam", "_fullev"]
G.RES = "runs/results"
data = {(n, tag): {c["id"]: (c, f, d) for c, f, d in G.load(n, tag)} for n in G.TEST for tag in TAGS}
tot, fix, miss = Counter(), {t: Counter() for t in TAGS}, Counter()
for k, r in enumerate(rows):
    t = lab[str(k)]
    tot[t] += 1
    for tag in TAGS:
        x = data[(r["set"], tag)].get(r["id"])
        if x is None:
            miss[tag] += 1
            continue
        fix[tag][t] += int(em(G.rule(*x, 1, 0, "cot"), r["gold"]))
print(f"{'type':34s} {'n':>3s} " + " ".join(f"{'gate' + tag:>12s}" for tag in TAGS))
for t, n in tot.most_common():
    print(f"{NAME[t]:34s} {n:3d} " + " ".join(f"{fix[tag][t]:12d}" for tag in TAGS))
print(f"{'all':34s} {sum(tot.values()):3d} " + " ".join(f"{sum(fix[tag].values()):12d}" for tag in TAGS))
print("missing ids:", dict(miss))

# Qwen2.5-7B, all 2Wiki test questions, per question type (reconciles the sample with Section V-J; added 2026-12-24)
QT = {json.loads(l)["id"]: json.loads(l).get("type", "?") for l in open("runs/index/2wiki_1000/questions.jsonl", encoding="utf-8")}
agg = {}
for c, f, d in data[("2wiki_1000", "_comp")].values():
    s = agg.setdefault(QT.get(c["id"], "?"), [0, 0, 0, 0, 0])
    a, b = em(G.a2d(c, f, d), c["gold"]), em(G.rule(c, f, d, 1, 0, "cot"), c["gold"])
    s[0] += 1; s[1] += a; s[2] += b; s[3] += int(b > a); s[4] += int(a > b)
for t, (n, a, b, fx, br) in agg.items():
    print(f"Qwen2.5-7B 2Wiki {t:18s} n={n} A2D {100 * a / n:.1f} gate {100 * b / n:.1f} gain {100 * (b - a) / n:+.1f} "
          f"fixes {fx} breaks {br}")