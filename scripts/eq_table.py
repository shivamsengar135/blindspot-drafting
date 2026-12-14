"""Paper numbers for Section 5.3 (equal compute), TEST sets, all from logged outputs (no GPU):
SC-5, self-drafting (frozen gate), BSD-std (frozen gate), BSD-pool* (gate chosen on dev, as scripts.equal_compute),
SC+BSD hybrid (drafter _xfam, weights (1,1,1,1.5) chosen on dev over six readers) and, where the 16-sample run
exists, SC-17. Prints EM/F1/Acc per method and dataset, and LaTeX-ready rows. p: one-sided paired bootstrap.
Usage: python -m scripts.eq_table > runs/eq_table.txt"""
import os

import scripts.hybrid_explore as H
from scripts import gate_explore as G
from specpath.metrics import acc, em, f1

READERS = {"Mistral-7B": "runs/r2/results", "OLMo-3-7B": "runs/rd_olmo3_7b/results",
           "Falcon3-7B": "runs/rd_falcon3_7b/results", "Qwen2.5-7B": "runs/results",
           "Granite-4.2-8B": "runs/rd_granite42_8b_long/results", "Qwen2.5-14B": "runs/rd_qwen25_14b/results"}
if os.environ.get("WITH_QWEN3"):  # seventh reader (job 70); off by default so old outputs reproduce
    READERS = {"Qwen3-8B": "runs/rd_qwen3_8b/results"} if os.environ.get("WITH_QWEN3") == "only" else \
        {**READERS, "Qwen3-8B": "runs/rd_qwen3_8b/results"}
W = (1, 1, 1, 1.5)
GRID = [(k, j, m) for k in (1, 2, 3, 4, 99) for j in (0, 1, 2, 4) for m in ("cot", "a2d")]
P = lambda v: 100 * sum(v) / len(v)


def pool_rule(root):
    G.RES = root
    sc = {g: sum(em(G.rule(c, f, d, *g), c["gold"]) for n in G.DEV for c, f, d in G.load(n, "_pool")) for g in GRID}
    return max(GRID, key=lambda g: (sc[g], -g[0]))


for name, root in READERS.items():
    pr = pool_rule(root)
    print(f"== {name} ({root}); pooled dev rule {pr}")
    em_rows = {}
    for n in G.TEST:
        G.RES = root
        std = {c["id"]: (c, f, d) for c, f, d in G.load(n, "")}
        pool = {c["id"]: (c, f, d) for c, f, d in G.load(n, "_pool")}
        xf = {c["id"]: (c, f, d) for c, f, d in G.load(n, "_xfam")}
        slf = {c["id"]: (c, f, d) for c, f, d in G.load(n, "_self")}
        p16 = f"{os.path.dirname(root)}/results_self16/{n}/specpath_nofallback.jsonl"
        s16 = {i: r["drafts"] for i, r in G.L(p16).items()} if os.path.exists(p16) else None
        ids = [i for i in std if i in pool and i in xf and i in slf]
        preds = {
            "SC-5": [H.scm(*std[i], slf[i][2], 4) for i in ids],
            "SelfDraft": [G.rule(*slf[i], *G.FIXED_RULE) for i in ids],
            "BSD-std": [G.rule(*std[i], *G.FIXED_RULE) for i in ids],
            "BSD-pool*": [G.rule(*pool[i], *pr) for i in ids],
            "SC+BSD": [H.hybrid(*xf[i], slf[i][2], *W) for i in ids],
        }
        if s16 is not None and all(i in s16 for i in ids):
            preds["SC-17"] = [H.scm(*std[i], s16[i], 16) for i in ids]
        gold = [std[i][0]["gold"] for i in ids]
        res = {k: ([em(p, g) for p, g in zip(v, gold)], [f1(p, g) for p, g in zip(v, gold)], [acc(p, g) for p, g in zip(v, gold)])
               for k, v in preds.items()}
        for k, (e, f_, a) in res.items():
            print(f"   {n:14s} {k:10s} EM {P(e):5.1f} F1 {P(f_):5.1f} Acc {P(a):5.1f}")
        hy = res["SC+BSD"][0]
        for rival in ("SC-5", "SC-17"):
            if rival in res:
                d = [x - y for x, y in zip(hy, res[rival][0])]
                print(f"   {n:14s} SC+BSD - {rival}: {P(hy) - P(res[rival][0]):+.1f} EM, p={G.boot(d):.3f}")
        em_rows[n] = {k: P(v[0]) for k, v in res.items()}
    keys = [k for k in next(iter(em_rows.values())) if all(k in r for r in em_rows.values())]
    print("   LaTeX EM (2Wiki/MuSiQue/HotpotQA): " + " & ".join(
        f"{k}: " + "/".join(f"{em_rows[n][k]:.1f}" for n in G.TEST) for k in keys))
