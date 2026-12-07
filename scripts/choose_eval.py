"""Offline selection rules over runs/results/<name>/choose.jsonl (+ force_answer / Abstain2Draft for reference)."""
import json
import random
import sys

from specpath.metrics import em, normalize

AB = {"unknown", "none", "not provided", "not mentioned", "n/a", "no information", ""}


def is_ab(p):
    return normalize(p) in AB or "not " in p.lower()[:12]


def boot(diff, rng=random.Random(0)):
    n = len(diff)
    return sum(sum(diff[rng.randrange(n)] for _ in range(n)) <= 0 for _ in range(2000)) / 2000


def pick(r, key, margin=0.0):
    cs = [c for c in r["cands"] if key in c]
    if not cs:
        return r["reader"] if not r["cands"] or not is_ab(r["reader"]) else r["cands"][0]["answer"]
    best = max(cs, key=lambda c: c[key])
    rd = [c for c in cs if "reader" in c["src"]]
    if rd and not is_ab(r["reader"]) and best[key] - rd[0][key] <= margin:
        return rd[0]["answer"]
    return best["answer"]


for name in sys.argv[1:]:
    tag = ""
    if ":" in name:
        name, tag = name.split(":")
    import os
    R = [json.loads(l) for l in open(f"{os.environ.get('RES', 'runs/results')}/{name}/choose{tag}.jsonl", encoding="utf-8")]
    n = len(R)
    res = {"reader": [em(r["reader"], r["gold"]) for r in R]}
    res["oracle"] = [max([em(c["answer"], r["gold"]) for c in r["cands"]] + [em(r["reader"], r["gold"])]) for r in R]
    for key in ("mc_lp", "mc_fwd", "pw", "mc_cot"):
        for m in (0.0, 0.2, 0.4):
            if key == "mc_cot" and m > 0:
                continue
            res[f"{key}@{m}"] = [em(pick(r, key, m), r["gold"]) for r in R]
    # ensemble: mc_lp + pw + mc_cot
    for r in R:
        for c in r["cands"]:
            if "mc_lp" in c:
                c["ens"] = c["mc_lp"] + c.get("pw", 0) + 0.5 * c.get("mc_cot", 0)
    for m in (0.0, 0.3):
        res[f"ens@{m}"] = [em(pick(r, "ens", m), r["gold"]) for r in R]
    print(f"{name}{tag} (n={n}, multi-candidate {sum(len(r['cands']) >= 2 for r in R)}):")
    for k, v in res.items():
        p = boot([a - b for a, b in zip(v, res["reader"])]) if k not in ("reader", "oracle") else float("nan")
        print(f"   {k:12s} EM {100 * sum(v) / n:5.1f}   p(>reader)={p:.3f}")
