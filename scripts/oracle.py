"""Headroom analysis: when the 7B single read is wrong, how often is some distilled-3B draft right?
Splits by reader abstained / reader answered-wrong, and tests simple arbiters (no new GPU work)."""
import json
import sys

from specpath.metrics import em, normalize

AB = {"unknown", "none", "not provided", "not mentioned", "n/a", "no information", ""}


def is_ab(p):
    return normalize(p) in AB or "not " in p.lower()[:12]


def L(p):
    return {json.loads(l)["id"]: json.loads(l) for l in open(p, encoding="utf-8")}


DDIR = "results_distilled"
args = sys.argv[1:]
if args and args[0].startswith("--ddir="):
    DDIR = args.pop(0).split("=", 1)[1]
for name in args:
    import os
    rd = L(f"{os.environ.get('RES', 'runs/results')}/{name}/chainrag.jsonl")
    p = f"runs/{DDIR}/{name}/specpath_nofallback.jsonl"
    dr = L(p if os.path.exists(p) else f"runs/{DDIR}/{name}/specpath.jsonl")
    ids = sorted(set(rd) & set(dr))
    c = dict(n=len(ids), rc=0, ab=0, ab_any=0, ab_top=0, wr=0, wr_any=0, wr_top=0, wr_topconf=0)
    gate = {t: 0 for t in (0.5, 0.9, 0.99, 0.999)}
    for i in ids:
        g, r, drafts = rd[i]["gold"], rd[i]["pred"], dr[i]["drafts"]
        ok = [em(d["answer"], g) for d in drafts]
        nonab = [d for d in drafts if not is_ab(d["answer"])]
        top = max(nonab, key=lambda d: d["p_yes"]) if nonab else None
        rc = em(r, g)
        c["rc"] += rc
        if rc:
            pass
        elif is_ab(r):
            c["ab"] += 1; c["ab_any"] += any(ok); c["ab_top"] += bool(top and em(top["answer"], g))
        else:
            c["wr"] += 1; c["wr_any"] += any(ok); c["wr_top"] += bool(top and em(top["answer"], g))
            # strong-consensus drafts disagreeing with reader
            if top and top["p_yes"] > 0.99 and sum(normalize(d["answer"]) == normalize(top["answer"]) for d in drafts) >= 3:
                c["wr_topconf"] += em(top["answer"], g)
        # arbiter: override a non-abstained reader when drafts unanimously disagree with p_yes > t
        for t in gate:
            pred = r
            if is_ab(r) and top:
                pred = top["answer"]
            elif top and top["p_yes"] > t and all(normalize(d["answer"]) == normalize(top["answer"]) for d in drafts) \
                    and normalize(top["answer"]) != normalize(r):
                pred = top["answer"]
            gate[t] += em(pred, g)
    n = c["n"]
    print(f"{name}: reader EM {100*c['rc']/n:.1f} | abstained-wrong {c['ab']} (any draft right {c['ab_any']}, top {c['ab_top']})"
          f" | answered-wrong {c['wr']} (any draft right {c['wr_any']}, top {c['wr_top']}, strong-consensus right {c['wr_topconf']})")
    print("   unanimous-override arbiter EM: " + ", ".join(f"t={t}: {100*v/n:.1f}" for t, v in gate.items()))
