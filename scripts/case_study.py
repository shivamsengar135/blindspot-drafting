"""Pick qualitative examples for the case-study table: overrides that fix the reader, overrides that break it,
and gate-blocked cases (a draft agrees with the wrong reader = echo). Prints question, gold, reader answer,
drafts, MC-CoT pick and outcome. Deterministic (first short questions in file order).
Usage: python -m scripts.case_study [results_root] [ds]"""
import sys

from scripts import gate_explore as G
from specpath.metrics import em, normalize

G.RES = sys.argv[1] if len(sys.argv) > 1 else "runs/r2/results"
ds = sys.argv[2] if len(sys.argv) > 2 else "2wiki_1000"
qs = {}
import json
for l in open(f"runs/index/{ds}/questions.jsonl", encoding="utf-8"):
    q = json.loads(l)
    qs[q["id"]] = q["question"]
buckets = {"FIX": [], "BREAK": [], "ECHO-BLOCKED": []}
for c, f, d in G.load(ds, ""):
    r = c["reader"]
    if G.is_ab(r) or len(qs[c["id"]]) > 110 or len(r) > 40:
        continue
    out = G.rule(c, f, d, *G.FIXED_RULE)
    pick = next((x["answer"] for x in c["cands"] if x.get("mc_cot") == 1.0), None)
    drafts = [x["answer"] for x in d]
    if out != r and em(out, c["gold"]) and not em(r, c["gold"]):
        b = "FIX"
    elif out != r and em(r, c["gold"]) and not em(out, c["gold"]):
        b = "BREAK"
    elif not em(r, c["gold"]) and any(normalize(a) == normalize(r) for a in drafts) and any(em(a, c["gold"]) for a in drafts):
        b = "ECHO-BLOCKED"
    else:
        continue
    buckets[b].append((qs[c["id"]], c["gold"], r, drafts, pick, out))
for b, xs in buckets.items():
    print(f"=== {b} ({len(xs)})")
    for q, g, r, dr, p, o in xs[:4]:
        print(f"Q: {q}\n   gold={g} | reader={r!r} | drafts={dr} | pick={p!r} | output={o!r}")
