"""Improvement loop, step 2 (2026-12-05; offline). Does blind-spot drafting add information that more same-evidence
samples do not?  (a) self-consistency saturation: SC-1/2/3/4/5 (greedy + first m samples); (b) SC+BSD hybrid:
weighted vote over greedy (wr) + the reader's 4 samples (ws each) + the MC-CoT choice (wc) + the 4 blind-spot
drafts (wd each); abstentions excluded, ties -> greedy. ONE global weight setting is chosen on DEV summed over all
readers given; TEST is printed once. The hybrid costs SC-5 + BSD, so its fair rival is SC with more samples
(see jobs/69_sc9.sh). Usage: python -m scripts.hybrid_explore <RES root> [...]"""
import sys
from collections import defaultdict

from scripts import gate_explore as G
from specpath.metrics import em, normalize

import os

ROOTS = [r.rstrip("/") for r in sys.argv[1:]]
TAG = os.environ.get("HTAG", "")  # drafter: "" standard, "_xfam" cross-family, "_pool" pooled
P = lambda v: 100 * sum(v) / len(v)
GRID = [(wr, ws, wc, wd) for wr in (1, 1.5, 2) for ws in (1,) for wc in (0, 1, 2, 3) for wd in (0, 0.5, 1, 1.5)]


def wvote(items, reader):
    s, first = defaultdict(float), {}
    for a, w in items:
        if w <= 0 or G.is_ab(a):
            continue
        k = normalize(a)
        s[k] += w
        first.setdefault(k, a)
    if not s:
        return None
    top = max(s.values())
    if not G.is_ab(reader) and s.get(normalize(reader), -1) >= top - 1e-9:
        return reader
    return first[max(s, key=s.get)]


def joined(root, names):
    G.RES = root
    out = []
    for n in names:
        std = {c["id"]: (c, f, d) for c, f, d in G.load(n, TAG)}
        slf = {c["id"]: d for c, f, d in G.load(n, "_self")}
        out += [(c, f, d, slf[i]) for i, (c, f, d) in std.items() if i in slf]
    return out


def hybrid(c, f, d, smp, wr, ws, wc, wd):
    cot = [x for x in c["cands"] if x.get("mc_cot") == 1.0]
    items = [(c["reader"], wr)] + [(x["answer"], ws) for x in smp] + \
            ([(cot[0]["answer"], wc)] if cot else []) + [(x["answer"], wd) for x in d]
    r = wvote(items, c["reader"])
    return r if r is not None else G.rule(c, f, d, *G.FIXED_RULE)


def scm(c, f, d, smp, m):
    r = wvote([(c["reader"], 1)] + [(x["answer"], 1) for x in smp[:m]], c["reader"])
    return r if r is not None else G.a2d(c, f, smp)  # SC never sees the drafts (same as equal_compute.sc)


def main():
    dev = {r: joined(r, G.DEV) for r in ROOTS}
    score = {g: sum(em(hybrid(*x, *g), x[0]["gold"]) for r in ROOTS for x in dev[r]) for g in GRID}
    best = max(GRID, key=lambda g: (score[g], -g[2], -g[3]))
    sc5 = sum(em(scm(*x, 4), x[0]["gold"]) for r in ROOTS for x in dev[r])
    print(f"DEV sum over {len(ROOTS)} readers: SC-5 {sc5} | best hybrid (wr,ws,wc,wd)={best}: {score[best]}")
    for g in sorted(GRID, key=lambda g: -score[g])[:8]:
        print("   dev", g, score[g])
    for r in ROOTS:
        for split, names in (("dev", G.DEV), ("test", G.TEST)):
            for n in names:
                X = joined(r, [n])
                gold = [x[0]["gold"] for x in X]
                scs = [P([em(scm(*x, m), x[0]["gold"]) for x in X]) for m in range(5)]
                bsd = [em(G.rule(c, f, d, *G.FIXED_RULE), c["gold"]) for c, f, d, _ in X]
                hy = [em(hybrid(*x, *best), g) for x, g in zip(X, gold)]
                s5 = [em(scm(*x, 4), g) for x, g in zip(X, gold)]
                print(f"{r} {split} {n}: SC-1..5 " + "/".join(f"{v:.1f}" for v in scs)
                      + f" | BSD-std {P(bsd):.1f} | SC+BSD {P(hy):.1f} || hybrid-SC5 {P(hy) - P(s5):+.1f} "
                      f"p={G.boot([a - b for a, b in zip(hy, s5)]):.3f}")


if __name__ == "__main__":
    main()
