"""Error analysis for the default mode (added 2026-12-24): the same 99 hand-labelled Qwen2.5-7B reader errors
(runs/error_sample.jsonl + runs/error_labels.tsv), recounted with BSD-Vote (four full-evidence drafts, weights
1/1/0/1.5): how many some full-evidence draft answers exactly right, and how many BSD-Vote fixes. No new labels.
Usage: python -m scripts.error_stats_vote > runs/error_stats_vote.txt"""
import json
from collections import Counter

from scripts.fullev_extra import W, load
from scripts.hybrid_explore import hybrid
from specpath.metrics import em

rows = [json.loads(l) for l in open("runs/error_sample.jsonl", encoding="utf-8")]
lab = dict(l.strip().split("\t") for l in list(open("runs/error_labels.tsv", encoding="utf-8"))[1:] if l.strip())
NAME = {"S": "surface/granularity mismatch", "A": "abstention", "B": "wrong bridge entity or relation",
        "T": "answer-type error", "C": "comparison / yes-no", "V": "wrong date or number", "G": "questionable gold",
        "O": "malformed output"}
cache = {}
tot, anyd, fix, old = Counter(), Counter(), Counter(), Counter()
for k, r in enumerate(rows):
    if r["set"] not in cache:
        ids, fe, xf, base, s4 = load("Qwen2.5-7B", r["set"])
        cache[r["set"]] = (fe, s4)
    fe, s4 = cache[r["set"]]
    c, f, d = fe[r["id"]]
    v = hybrid(c, f, d, s4[r["id"]], *W)
    t = lab[str(k)]
    tot[t] += 1
    anyd[t] += int(any(em(x["answer"], r["gold"]) for x in d))
    fix[t] += int(em(v, r["gold"]))
    old[t] += int(r["fixed"])
print(f"{'type':34s} {'n':>3s} {'some full-ev draft EM':>21s} {'fixed by BSD-Vote':>17s} {'(SC-5+subset)':>13s}")
for t, n in tot.most_common():
    print(f"{NAME[t]:34s} {n:3d} {anyd[t]:21d} {fix[t]:17d} {old[t]:13d}")
print(f"{'all':34s} {sum(tot.values()):3d} {sum(anyd.values()):21d} {sum(fix.values()):17d} {sum(old.values()):13d}")
