"""Improvement loop, step 4 (2026-12-07; offline): confidence-gated SC+BSD. Self-consistency first (greedy + 4
samples); if its majority share (top votes / non-abstaining votes) is >= tau, keep the SC answer and skip drafting;
otherwise run the frozen hybrid vote (drafter _xfam, weights (1,1,1,1.5)). tau is chosen ONCE on dev summed over all
readers given; test printed once. Also reports the fraction of questions that need drafts (cost saving).
Usage: python -m scripts.gated_hybrid <RES root> [...]"""
import sys
from collections import Counter

from scripts import gate_explore as G
from scripts.hybrid_explore import hybrid, joined, scm
from specpath.metrics import em, normalize

W = (1, 1, 1, 1.5)
TAUS = (0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01)  # 0.0 = never draft (pure SC-5); 1.01 = always hybrid
P = lambda v: 100 * sum(v) / len(v)
G_TAG = "_xfam"


def share(c, smp):
    v = [normalize(x) for x in [c["reader"]] + [s["answer"] for s in smp] if not G.is_ab(x)]
    return max(Counter(v).values()) / len(v) if v else 0.0


def gated(c, f, d, smp, tau):
    if share(c, smp) >= tau:
        return scm(c, f, d, smp, 4), 0
    return hybrid(c, f, d, smp, *W), 1


def main():
    import scripts.hybrid_explore as H
    H.TAG = G_TAG
    roots = [r.rstrip("/") for r in sys.argv[1:]]
    dev = {r: H.joined(r, G.DEV) for r in roots}
    sc = {t: sum(em(gated(*x, t)[0], x[0]["gold"]) for r in roots for x in dev[r]) for t in TAUS}
    best = max(TAUS, key=lambda t: (sc[t], -t))  # ties -> lower tau (fewer drafts)
    print("DEV correct by tau:", {t: sc[t] for t in TAUS}, "-> tau", best)
    for r in roots:
        for split, names in (("dev", G.DEV), ("test", G.TEST)):
            for n in names:
                X = H.joined(r, [n])
                gold = [x[0]["gold"] for x in X]
                out = [gated(*x, best) for x in X]
                g = [em(a, y) for (a, _), y in zip(out, gold)]
                h = [em(hybrid(*x, *W), y) for x, y in zip(X, gold)]
                s5 = [em(scm(*x, 4), y) for x, y in zip(X, gold)]
                need = P([u for _, u in out])
                print(f"{r} {split} {n}: SC-5 {P(s5):.1f} | hybrid {P(h):.1f} | gated {P(g):.1f} (drafts on {need:.0f}%)"
                      f" || gated-SC5 {P(g) - P(s5):+.1f} p={G.boot([a - b for a, b in zip(g, s5)]):.3f}")


if __name__ == "__main__":
    main()
