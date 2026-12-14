"""Token-matched variant of SC-5 + BSD (2026-12-07): the vote WITHOUT the reader's MC-CoT call, i.e. greedy (1) +
4 reader samples (1 each) + 4 cross-family drafts (weight wd). The MC-CoT call runs on ~75-80% of questions and makes
the headline hybrid cost more 7B tokens than SC-17; without it the extra cost is SC-5 + 4 3B drafts.
wd chosen on DEV summed over all six readers (dev rule also decides whether this variant replaces the headline).
Test printed once: vs SC-5 (6 readers) and vs SC-17 (3 readers). Also token cost per question (7B-equivalent).
Usage: python -m scripts.nomc_hybrid > runs/nomc_hybrid.txt"""
import json
import os

from scripts import gate_explore as G
from scripts.controls_offline import MAIN3, ROOTS, holm, jl, load, vote
from scripts.hybrid_explore import hybrid, scm
from specpath.metrics import em

P = lambda v: 100 * sum(v) / len(v)
W = (1, 1, 1, 1.5)
WS = (0.5, 1, 1.5, 2)
dev = {}
for r in ROOTS:
    for n in G.DEV:
        x, s4 = load(r, n)
        dev[(r, n)] = [(x[i], s4[i]) for i in x if i in s4]
nomc = {w: sum(em(vote(t[0], s, [d["answer"] for d in t[2]], w), t[0]["gold"]) for X in dev.values() for t, s in X)
        for w in WS}
full = sum(em(hybrid(*t, s, *W), t[0]["gold"]) for X in dev.values() for t, s in X)
sc5 = sum(em(scm(*t, s, 4), t[0]["gold"]) for X in dev.values() for t, s in X)
wd = max(WS, key=lambda w: nomc[w])
print(f"DEV correct, 6 readers: SC-5 {sc5} | headline SC-5+BSD (with MC-CoT) {full} | no-MC-CoT by wd {nomc} -> wd={wd}")
print(f"dev rule: {'no-MC-CoT variant is better on dev' if nomc[wd] > full else 'headline (with MC-CoT) stays'}")

print("\nTEST EM: SC-5 | no-MC hybrid | headline | (no-MC - SC-5, p) ; SC-17 where available (no-MC - SC-17, p)")
ps = []
for r in ROOTS:
    for n in G.TEST:
        x, s4 = load(r, n)
        ids = [i for i in x if i in s4]
        gold = [x[i][0]["gold"] for i in ids]
        a = [em(scm(*x[i], s4[i], 4), g) for i, g in zip(ids, gold)]
        b = [em(vote(x[i][0], s4[i], [d["answer"] for d in x[i][2]], wd), g) for i, g in zip(ids, gold)]
        h = [em(hybrid(*x[i], s4[i], *W), g) for i, g in zip(ids, gold)]
        p = G.boot([u - v for u, v in zip(b, a)])
        ps.append(p)
        line = f"   {r:14s} {n:14s} {P(a):.1f} | {P(b):.1f} | {P(h):.1f} | {P(b) - P(a):+.1f} p={p:.3f}"
        s16 = jl(f"{ROOTS[r]}/results_self16/{n}/specpath_nofallback.jsonl")
        if s16:
            c = [i for i in ids if i in s16]
            g2 = [x[i][0]["gold"] for i in c]
            s17 = [em(scm(*x[i], s16[i], 16), g) for i, g in zip(c, g2)]
            b2 = [em(vote(x[i][0], s4[i], [d["answer"] for d in x[i][2]], wd), g) for i, g in zip(c, g2)]
            line += f" || SC-17 {P(s17):.1f}, no-MC - SC-17 {P(b2) - P(s17):+.1f} p={G.boot([u - v for u, v in zip(b2, s17)]):.3f}"
        print(line)
adj = holm(ps)
print(f"no-MC vs SC-5: raw p<.05 {sum(p < .05 for p in ps)}/18, Holm {sum(q < .05 for q in adj)}/18, "
      f"positive {sum(1 for p in ps if p < .5)}/18")

print("\nCOST, extra 7B-equivalent tokens per question beyond the greedy read (3B tokens x 3/7; prompt counted once"
      " per request, as in the cost table):")
for r in MAIN3:
    for n in G.TEST:
        s4 = json.load(open(f"{ROOTS[r]}/results_self/{n}/summary.json"))
        s16 = json.load(open(f"{ROOTS[r]}/results_self16/{n}/summary.json"))
        xf = json.load(open(f"{ROOTS[r]}/results_xfam/{n}/summary.json"))["results"]["specpath_nofallback"]
        g1 = s16["gen_tokens_per_q"] / 16
        sc = {k: s16["prompt_tokens_per_q"] + g1 * (k - 1) for k in (5, 9, 13, 17)}
        draft = xf["drafter_tok_per_q"] * 3 / 7
        print(f"   {r:12s} {n:14s} SC-5/9/13/17 " + "/".join(f"{v:.0f}" for v in sc.values())
              + f" | no-MC hybrid {sc[5] + draft:.0f} | + reader scoring {xf['verifier_tok_per_q']:.0f}"
              f" | measured s/q: SC-5 {s4['sec_per_q']:.2f}, SC-17 {s16['sec_per_q']:.2f}, drafting+scoring {xf['sec_per_q']:.2f}")
