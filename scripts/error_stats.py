"""Summarise the hand-labelled error sample (runs/error_sample.jsonl + runs/error_labels.tsv).
Labels: S surface/granularity mismatch (answer right or nearly right, EM fails), A abstention, B wrong bridge entity
or relation (wrong hop), T answer-type error (answers another slot: year for film, company for person, ...),
C comparison / yes-no error, V wrong date or number, G gold label questionable, O malformed output.
Usage: python -m scripts.error_stats > runs/error_stats.txt"""
import json
from collections import Counter

from specpath.metrics import acc, em

rows = [json.loads(l) for l in open("runs/error_sample.jsonl", encoding="utf-8")]
lab = dict(l.strip().split("\t") for l in list(open("runs/error_labels.tsv", encoding="utf-8"))[1:] if l.strip())
NAME = {"S": "surface/granularity mismatch", "A": "abstention", "B": "wrong bridge entity or relation",
        "T": "answer-type error", "C": "comparison / yes-no", "V": "wrong date or number", "G": "questionable gold",
        "O": "malformed output"}
tot, anyd, fix, racc = Counter(), Counter(), Counter(), Counter()
for k, r in enumerate(rows):
    c = lab[str(k)]
    tot[c] += 1
    anyd[c] += any(em(d, r["gold"]) for d in r["drafts"])
    fix[c] += r["fixed"]
    racc[c] += acc(r["reader"], r["gold"])
print(f"{'type':34s} {'n':>3s} {'%':>4s} {'reader Acc':>10s} {'some draft EM':>13s} {'fixed by SC-5+BSD':>17s}")
for c, n in tot.most_common():
    print(f"{NAME[c]:34s} {n:3d} {100 * n / len(rows):4.0f} {racc[c]:10.0f} {anyd[c]:13.0f} {fix[c]:17.0f}")
print(f"{'all':34s} {len(rows):3d}  100 {sum(racc.values()):10.0f} {sum(anyd.values()):13.0f} {sum(fix.values()):17.0f}")
by = Counter((r["set"], lab[str(k)]) for k, r in enumerate(rows))
for s in ("2wiki_1000", "musique_1000", "hotpotqa_1000"):
    print(s, {NAME[c][:12]: by[(s, c)] for c in NAME if by[(s, c)]})
