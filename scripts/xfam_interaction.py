"""Interaction test: standard (Qwen2.5-3B) vs cross-family (SmolLM3-3B) drafter for three readers.
Per reader: overlap (rescue / echo) with each drafter, and the paired bootstrap rule(xfam) - rule(std) per test set.
Usage: python -m scripts.xfam_interaction"""
from scripts import gate_explore as G
from specpath.metrics import em, normalize

READERS = {"Granite-4.2-8B": "runs/rd_granite42_8b_long/results", "Granite-4.2-8B-384": "runs/rd_granite42_8b/results",
"Mistral-7B": "runs/r2/results",
           "OLMo-3-7B": "runs/rd_olmo3_7b/results", "Falcon3-7B": "runs/rd_falcon3_7b/results",
           "Qwen2.5-7B": "runs/results", "Qwen2.5-14B": "runs/rd_qwen25_14b/results",
           "Qwen3-8B": "runs/rd_qwen3_8b/results"}  # seventh reader (job 70); select with an argument


def stats(tag):
    err = resc = echo = 0
    for ds in G.TEST:
        for c, _, drafts in G.load(ds, tag):
            r = c["reader"]
            if G.is_ab(r) or em(r, c["gold"]):
                continue
            ans = [d["answer"] for d in drafts]
            err += 1
            resc += any(em(a, c["gold"]) for a in ans)
            echo += any(normalize(a) == normalize(r) for a in ans)
    return err, 100 * resc / err, 100 * echo / err


import os
import sys

only = sys.argv[1:]  # optional reader names to restrict to
for name, res in READERS.items():
    if (only and name not in only) or not all(os.path.exists(f"{res}/{ds}/choose_xfam.jsonl") for ds in G.TEST):
        continue
    G.RES = res
    print(f"== {name}")
    for tag in ("", "_xfam"):
        e, rs, ec = stats(tag)
        print(f"   drafter{tag or '_std':6s} errors {e} rescue {rs:.1f}% echo {ec:.1f}%")
    deltas = []
    for ds in G.TEST:
        a = G.evaluate([ds], "_xfam", lambda c, f, d: G.rule(c, f, d, *G.FIXED_RULE))
        b = G.evaluate([ds], "", lambda c, f, d: G.rule(c, f, d, *G.FIXED_RULE))
        d = 100 * (sum(a) - sum(b)) / len(a)
        deltas.append(d)
        print(f"   {ds}: xfam {100 * sum(a) / len(a):.1f} std {100 * sum(b) / len(b):.1f} d={d:+.1f} "
              f"p(xfam>std)={G.boot([x - y for x, y in zip(a, b)]):.3f}")
    print(f"   mean delta {sum(deltas) / len(deltas):+.2f}")
