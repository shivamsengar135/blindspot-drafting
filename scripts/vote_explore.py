"""Improvement loop, step 1 (2026-12-05; offline, no new model calls, same compute as BSD):
BSD-Vote = weighted vote over the reader's greedy answer (weight wr), the MC-CoT choice (wc) and each of the 4 drafts
(weight 1, or the reader's P(Yes) if pw=1); abstentions excluded, ties -> the reader. If everything abstains, the
standard BSD rule decides. ONE global (wr, wc, pw) is chosen on DEV summed over all readers given, then reported once
on TEST per reader against BSD-std and the equal-compute baselines (SC-5, SelfDraft) when their samples exist.
Usage: python -m scripts.vote_explore <RES root> [<RES root> ...]"""
import sys
from collections import Counter, defaultdict
from types import SimpleNamespace

from scripts import gate_explore as G
from specpath.metrics import em, normalize


def _sc(c, f, d):
    """Self-consistency, identical to scripts.equal_compute.sc (copied: importing that module runs it)."""
    votes = [x for x in [c["reader"]] + [s["answer"] for s in d] if not G.is_ab(x)]
    if not votes:
        return G.a2d(c, f, d)
    cnt = Counter(normalize(x) for x in votes)
    top = max(cnt.values())
    if cnt[normalize(c["reader"])] == top and not G.is_ab(c["reader"]):
        return c["reader"]
    return next(x for x in votes if cnt[normalize(x)] == top)


E = SimpleNamespace(sc=_sc)

ROOTS = [r.rstrip("/") for r in sys.argv[1:]]
GRID = [(wr, wc, pw) for wr in (1, 1.5, 2, 2.5, 3, 4) for wc in (0, 1, 1.5, 2, 3) for pw in (0, 1)]
P = lambda v: 100 * sum(v) / len(v)


def vote(c, f, d, wr, wc, pw):
    s = defaultdict(float)
    first = {}
    cot = [x for x in c["cands"] if x.get("mc_cot") == 1.0]
    items = [(c["reader"], wr)] + ([(cot[0]["answer"], wc)] if cot else []) + \
            [(x["answer"], x.get("p_yes", 1.0) if pw else 1.0) for x in d]
    for a, w in items:
        if G.is_ab(a) or w <= 0:
            continue
        k = normalize(a)
        s[k] += w
        first.setdefault(k, a)
    if not s:
        return G.rule(c, f, d, *G.FIXED_RULE)
    top = max(s.values())
    if not G.is_ab(c["reader"]) and s.get(normalize(c["reader"]), -1) >= top - 1e-9:
        return c["reader"]
    return first[max(s, key=s.get)]


def data(root, names, tag=""):
    G.RES = root
    return [x for n in names for x in G.load(n, tag)]


dev = {r: data(r, G.DEV) for r in ROOTS}
score = {g: sum(em(vote(c, f, d, *g), c["gold"]) for r in ROOTS for c, f, d in dev[r]) for g in GRID}
std_dev = sum(em(G.rule(c, f, d, *G.FIXED_RULE), c["gold"]) for r in ROOTS for c, f, d in dev[r])
best = max(GRID, key=lambda g: (score[g], -g[0]))
print(f"DEV (sum over {len(ROOTS)} readers): BSD-std {std_dev} | best vote {best}: {score[best]}")
for g in sorted(GRID, key=lambda g: -score[g])[:8]:
    print("   dev", g, score[g])
for r in ROOTS:
    for split, names in (("dev", G.DEV), ("test", G.TEST)):
        for n in names:
            rows = data(r, [n])
            v = [em(vote(c, f, d, *best), c["gold"]) for c, f, d in rows]
            s = [em(G.rule(c, f, d, *G.FIXED_RULE), c["gold"]) for c, f, d in rows]
            line = f"{r} {split} {n}: BSD-std {P(s):.1f} | BSD-Vote {P(v):.1f}"
            try:
                selfr = {c["id"]: (c, f, d) for c, f, d in data(r, [n], "_self")}
                ids = [c["id"] for c, _, _ in rows]
                sc = [em(E.sc(*selfr[i]), selfr[i][0]["gold"]) for i in ids]
                sd = [em(G.rule(*selfr[i], *G.FIXED_RULE), selfr[i][0]["gold"]) for i in ids]
                bb = sc if P(sc) >= P(sd) else sd
                line += f" | SC-5 {P(sc):.1f} | SelfDraft {P(sd):.1f} || Vote-bestEq {P(v) - P(bb):+.1f} p={G.boot([x - y for x, y in zip(v, bb)]):.3f}"
            except (FileNotFoundError, KeyError):
                pass
            print(line)
