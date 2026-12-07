"""Improvement loop, step 5 (2026-12-07; offline): soft-match vote. Same frozen hybrid (drafter _xfam, weights
(1,1,1,1.5)) but answers whose normalized token sequences contain one another (e.g. "istanbul" and "beyazit in fatih
istanbul") pool their votes; the winning cluster outputs its single most-weighted surface form (ties -> greedy reader's
form if in the cluster). Applied to SC-5 as well (SC-soft) so the comparison stays like for like.
Decision on DEV (sum over all readers): adopt only if soft hybrid beats hard hybrid on dev. Test printed once.
Usage: python -m scripts.soft_vote <RES root> [...]"""
import sys
from collections import defaultdict

import scripts.hybrid_explore as H
from scripts import gate_explore as G
from specpath.metrics import em, normalize

H.TAG = "_xfam"
W = (1, 1, 1, 1.5)
P = lambda v: 100 * sum(v) / len(v)


def contains(a, b):
    ta, tb = a.split(), b.split()
    if not ta or not tb:
        return False
    s, l = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
    return any(l[i:i + len(s)] == s for i in range(len(l) - len(s) + 1))


def soft(items, reader):
    w, form = defaultdict(float), defaultdict(lambda: defaultdict(float))
    for a, x in items:
        if x <= 0 or G.is_ab(a):
            continue
        k = normalize(a)
        w[k] += x
        form[k][a] += x
    if not w:
        return None
    keys = list(w)
    score = {k: sum(w[o] for o in keys if contains(k, o)) for k in keys}  # cluster mass around each key
    top = max(score.values())
    rk = normalize(reader)
    if not G.is_ab(reader) and rk in score and score[rk] >= top - 1e-9:
        return reader
    best = max(keys, key=lambda k: (score[k], w[k]))
    return max(form[best], key=form[best].get)


def items(c, d, smp, wr, ws, wc, wd, drafts=True):
    cot = [x for x in c["cands"] if x.get("mc_cot") == 1.0]
    it = [(c["reader"], wr)] + [(x["answer"], ws) for x in smp]
    if drafts:
        it += ([(cot[0]["answer"], wc)] if cot else []) + [(x["answer"], wd) for x in d]
    return it


def hyb_soft(c, f, d, smp):
    r = soft(items(c, d, smp, *W), c["reader"])
    return r if r is not None else G.rule(c, f, d, *G.FIXED_RULE)


def sc_soft(c, f, d, smp):
    r = soft(items(c, d, smp, 1, 1, 0, 0, drafts=False), c["reader"])
    return r if r is not None else G.a2d(c, f, smp)


def main():
    roots = [r.rstrip("/") for r in sys.argv[1:]]
    dev = {r: H.joined(r, G.DEV) for r in roots}
    tot = lambda fn: sum(em(fn(*x), x[0]["gold"]) for r in roots for x in dev[r])
    hard = tot(lambda c, f, d, s: H.hybrid(c, f, d, s, *W))
    sft = tot(hyb_soft)
    print(f"DEV: SC-5 {tot(lambda c, f, d, s: H.scm(c, f, d, s, 4))} | SC-soft {tot(sc_soft)} | hybrid hard {hard} | hybrid soft {sft}"
          f" -> {'ADOPT soft' if sft > hard else 'keep hard'}")
    for r in roots:
        for split, names in (("dev", G.DEV), ("test", G.TEST)):
            for n in names:
                X = H.joined(r, [n])
                g = [x[0]["gold"] for x in X]
                s5 = [em(H.scm(*x, 4), y) for x, y in zip(X, g)]
                ss = [em(sc_soft(*x), y) for x, y in zip(X, g)]
                hh = [em(H.hybrid(*x, *W), y) for x, y in zip(X, g)]
                hs = [em(hyb_soft(*x), y) for x, y in zip(X, g)]
                bb = s5 if P(s5) >= P(ss) else ss
                print(f"{r} {split} {n}: SC-5 {P(s5):.1f} | SC-soft {P(ss):.1f} | hybrid {P(hh):.1f} | hybrid-soft {P(hs):.1f}"
                      f" || soft-bestSC {P(hs) - P(bb):+.1f} p={G.boot([a - b for a, b in zip(hs, bb)]):.3f}")


if __name__ == "__main__":
    main()
