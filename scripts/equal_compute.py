"""Equal-compute comparison for one reader on a split (dev or test): A2D, BSD (standard drafter), BSD (pooled
drafter), self-consistency (majority vote over the greedy answer + 4 reader samples; ties -> greedy), and
self-drafting (reader samples replace the drafts in the same MC-CoT + gate). Rule: frozen (1,0,'cot') and,
for pooled/self, also the dev-best rule from gate_explore's grid (reported separately).
Usage: python -m scripts.equal_compute <RES root> dev|test"""
import sys
from collections import Counter

from scripts import gate_explore as G
from specpath.metrics import em, normalize

G.RES = sys.argv[1].rstrip("/")
split = G.DEV if (len(sys.argv) < 3 or sys.argv[2] == "dev") else G.TEST
GRID = [(k, j, m) for k in (1, 2, 3, 4, 99) for j in (0, 1, 2, 4) for m in ("cot", "a2d")]


def sc(c, f, d):
    """Self-consistency: majority over greedy reader answer + samples (abstentions excluded); ties -> greedy."""
    votes = [x for x in [c["reader"]] + [s["answer"] for s in d] if not G.is_ab(x)]
    if not votes:
        return G.a2d(c, f, d)
    cnt = Counter(normalize(x) for x in votes)
    top = max(cnt.values())
    if cnt[normalize(c["reader"])] == top and not G.is_ab(c["reader"]):
        return c["reader"]
    return next(x for x in votes if cnt[normalize(x)] == top)


def total(tag, fn, names):
    return [em(fn(c, f, d), c["gold"]) for n in names for c, f, d in G.load(n, tag)]


P = lambda v: 100 * sum(v) / len(v)
dev_best = {}
for tag in ("_pool", "_self"):
    try:
        scores = {g: sum(total(tag, lambda c, f, d, g=g: G.rule(c, f, d, *g), G.DEV)) for g in GRID}
        dev_best[tag] = max(GRID, key=lambda g: (scores[g], -g[0]))
    except FileNotFoundError:
        dev_best[tag] = None
print("dev-best rules:", dev_best)
for n in split:
    row = {}
    try:
        row["A2D"] = total("", G.a2d, [n])
        row["BSD-std"] = total("", lambda c, f, d: G.rule(c, f, d, *G.FIXED_RULE), [n])
        row["SC-5"] = total("_self", sc, [n])
        row["SelfDraft"] = total("_self", lambda c, f, d: G.rule(c, f, d, *G.FIXED_RULE), [n])
        if dev_best["_self"]:
            row["SelfDraft*"] = total("_self", lambda c, f, d: G.rule(c, f, d, *dev_best["_self"]), [n])
    except FileNotFoundError as e:
        print(f"{n}: missing {e.filename}")
        continue
    try:
        row["BSD-pool"] = total("_pool", lambda c, f, d: G.rule(c, f, d, *G.FIXED_RULE), [n])
        if dev_best["_pool"]:
            row["BSD-pool*"] = total("_pool", lambda c, f, d: G.rule(c, f, d, *dev_best["_pool"]), [n])
    except FileNotFoundError:
        pass
    # Headline BSD variant is fixed in advance (dev-selected pooled rule if available, else the frozen standard BSD),
    # never chosen on test; the baseline side takes the best of the three on test (conservative).
    best_bsd = "BSD-pool*" if "BSD-pool*" in row else "BSD-std"
    best_eq = max(("SC-5", "SelfDraft", "SelfDraft*"), key=lambda k: P(row[k]) if k in row else -1)
    diff = [x - y for x, y in zip(row[best_bsd], row[best_eq])]
    print(f"{n}: " + " | ".join(f"{k} {P(v):.1f}" for k, v in row.items())
          + f" || {best_bsd} - {best_eq} = {P(row[best_bsd]) - P(row[best_eq]):+.1f} p={G.boot(diff):.3f}")
