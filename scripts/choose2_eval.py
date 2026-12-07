"""Evaluate selection rules on choose2.jsonl (contains choose.jsonl scores too)."""
import json
import random
import sys

from specpath.metrics import em, normalize

AB = {"unknown", "none", "not provided", "not mentioned", "n/a", "no information", ""}


def is_ab(p):
    return normalize(p) in AB or "not " in p.lower()[:12]


def boot(diff, rng=None):
    rng = rng or random.Random(0)
    n = len(diff)
    return sum(sum(diff[rng.randrange(n)] for _ in range(n)) <= 0 for _ in range(2000)) / 2000


def select(r, score, keep_reader_ties=True):
    cs = [c for c in r["cands"] if score(c) is not None]
    if not cs:
        return r["reader"] if not is_ab(r["reader"]) or not r["cands"] else r["cands"][0]["answer"]
    best = max(score(c) for c in cs)
    top = [c for c in cs if score(c) == best]
    rd = [c for c in top if "reader" in c["src"]]
    if rd and keep_reader_ties:
        return rd[0]["answer"]
    # tie-break: more draft support, then mc_lp
    return max(top, key=lambda c: (len(c["src"]), c.get("mc_lp", 0)))["answer"]


def nd(c):
    return sum(s == "draft" for s in c["src"]) / 4


RULES = {
    "mc_cot": lambda c: c.get("mc_cot"),
    "cot3": lambda c: c.get("cot3"),
    "cotcite": lambda c: c.get("cotcite"),
    "chain": lambda c: c.get("chain"),
    "cot3+cite": lambda c: None if "cot3" not in c else c["cot3"] + c.get("cotcite", 0),
    "cot3+cite+chain": lambda c: None if "cot3" not in c else c["cot3"] + c.get("cotcite", 0) + c.get("chain", 0),
    "all+mccot": lambda c: None if "cot3" not in c else c["cot3"] + c.get("cotcite", 0) + c.get("chain", 0) + c.get("mc_cot", 0),
    "all+support": lambda c: None if "cot3" not in c else c["cot3"] + c.get("cotcite", 0) + c.get("chain", 0) + c.get("mc_cot", 0) + nd(c),
    "chain+support": lambda c: None if "chain" not in c else c["chain"] + 0.5 * nd(c),
}

for name in sys.argv[1:]:
    R = [json.loads(l) for l in open(f"runs/results/{name}/choose2.jsonl", encoding="utf-8")]
    n = len(R)
    res = {"reader": [em(r["reader"], r["gold"]) for r in R],
           "oracle": [max([em(c["answer"], r["gold"]) for c in r["cands"]] + [em(r["reader"], r["gold"])]) for r in R]}
    for k, f in RULES.items():
        res[k] = [em(select(r, f), r["gold"]) for r in R]
    print(f"{name} (n={n})")
    for k, v in res.items():
        p = boot([a - b for a, b in zip(v, res["reader"])]) if k not in ("reader", "oracle") else float("nan")
        print(f"   {k:16s} EM {100 * sum(v) / n:5.1f}  p(>reader)={p:.3f}")
