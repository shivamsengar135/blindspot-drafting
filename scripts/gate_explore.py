"""Gated selection rules, chosen on DEV (sum over the 3 dev sets), then reported once on TEST.
A rule keeps a non-abstaining reader unless the MC-CoT choice is supported by >= k drafts and at most j drafts agree
with the reader; an abstaining reader takes the MC-CoT choice (or forced answer / top-P(Yes) draft = Abstain2Draft).
Usage: python -m scripts.gate_explore [tag]   (tag "" = standard drafter, "_comp" = complementary drafter)"""
import json
import os
import random
import sys

from specpath.metrics import em, normalize

AB = {"unknown", "none", "not provided", "not mentioned", "n/a", "no information", ""}
RES = os.environ.get("RES", "runs/results")
DDIR = os.environ.get("DDIR", "")  # drafts root for Abstain2Draft reference; default by tag


def is_ab(p):
    return normalize(p) in AB or "not " in p.lower()[:12]


def L(p):
    return {json.loads(l)["id"]: json.loads(l) for l in open(p, encoding="utf-8")}


def boot(diff, seed=0):
    """One-sided paired bootstrap p (2000 resamples); a fresh seeded RNG per call keeps p order-independent."""
    rng = random.Random(seed)
    n = len(diff)
    return sum(sum(diff[rng.randrange(n)] for _ in range(n)) <= 0 for _ in range(2000)) / 2000


def load(name, tag):
    C = L(f"{RES}/{name}/choose{tag}.jsonl")
    F = L(f"{RES}/{name}/force_answer.jsonl")
    # drafts live beside RES (runs/results -> runs/results_distilled; runs/rd_X/results -> runs/rd_X/results_distilled):
    # each reader re-scores its own drafts, so never mix one reader's choose files with another's drafts.
    # tag "" -> results_distilled; any other tag (e.g. _comp, _xfam) -> results<tag>
    dd = DDIR or os.path.join(os.path.dirname(RES.rstrip("/")), f"results{tag}" if tag else "results_distilled")
    p = f"{dd}/{name}/specpath_nofallback.jsonl"
    D = L(p if os.path.exists(p) else f"{dd}/{name}/specpath.jsonl")
    return [(C[i], F[i], D.get(i, {}).get("drafts", [])) for i in C]


def a2d(c, f, drafts):
    if not is_ab(c["reader"]):
        return c["reader"]
    if not is_ab(f["pred"]):
        return f["pred"]
    nonab = [d for d in drafts if not is_ab(d["answer"])]
    return max(nonab, key=lambda d: d["p_yes"])["answer"] if nonab else f["pred"]


def rule(c, f, drafts, k, j, ab_mode):
    cot = [x for x in c["cands"] if x.get("mc_cot") == 1.0]
    choice = cot[0] if cot else None
    if is_ab(c["reader"]):
        if ab_mode == "cot" and choice:
            return choice["answer"]
        return a2d(c, f, drafts)
    if choice is None or "reader" in choice["src"]:
        return c["reader"]
    sup = choice["src"].count("draft")
    rsup = sum(normalize(d["answer"]) == normalize(c["reader"]) for d in drafts)
    return choice["answer"] if (sup >= k and rsup <= j) else c["reader"]


FIXED_RULE = (1, 0, "cot")  # global rule, fixed from the Qwen-7B and Mistral-7B dev sets


def evaluate(names, tag, fn):
    out = []
    for n in names:
        out += [em(fn(c, f, d), c["gold"]) for c, f, d in load(n, tag)]
    return out


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "_comp"
    _run(tag)


DEV = ["2wiki_300_o1000", "musique_300_o1000", "hotpotqa_300_o1000"]
TEST = ["2wiki_1000", "musique_1000", "hotpotqa_1000"]


def _run(tag):
    grid = [(k, j, m) for k in (1, 2, 3, 4, 99) for j in (0, 1, 2, 4) for m in ("cot", "a2d")]
    dev = {g: sum(evaluate(DEV, tag, lambda c, f, d, g=g: rule(c, f, d, *g))) for g in grid}
    base_dev = sum(evaluate(DEV, tag, a2d))
    best = max(grid, key=lambda g: (dev[g], -g[0]))
    print(f"[{tag or 'std'}] dev total correct: Abstain2Draft {base_dev}, best rule k={best[0]} j={best[1]} ab={best[2]}: {dev[best]}")
    for g in sorted(grid, key=lambda g: -dev[g])[:6]:
        print("   dev", g, dev[g])
    FIX = FIXED_RULE
    print(f"TEST (dev-best rule {best}; global rule {FIX}):")
    for n in TEST:
        r = evaluate([n], tag, lambda c, f, d: rule(c, f, d, *best))
        g = evaluate([n], tag, lambda c, f, d: rule(c, f, d, *FIX))
        a = evaluate([n], tag, a2d)
        fo = [em(f["pred"], c["gold"]) for c, f, _ in load(n, tag)]
        rd = [em(c["reader"], c["gold"]) for c, _, _ in load(n, tag)]
        orc = [max([em(x["answer"], c["gold"]) for x in c["cands"]] + [em(c["reader"], c["gold"])]) for c, _, _ in load(n, tag)]
        P = lambda v: 100 * sum(v) / len(v)
        print(f"   {n}: reader {P(rd):.1f} | force {P(fo):.1f} | Abstain2Draft {P(a):.1f} | dev-best {P(r):.1f} | "
              f"GLOBAL {P(g):.1f} p(>A2D)={boot([x - y for x, y in zip(g, a)]):.3f} p(>force)={boot([x - y for x, y in zip(g, fo)]):.3f} | oracle {P(orc):.1f}")


if __name__ == "__main__":
    main()
