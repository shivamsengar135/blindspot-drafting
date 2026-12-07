"""Fair high-budget rival for the SC+BSD hybrid (job 66c): self-consistency with up to 16 reader samples (SC-17).
Hybrid = frozen headline from hybrid_explore (drafter _xfam, weights (1,1,1,1.5), chosen on dev over 6 readers),
built from the 4-sample run (_self). SC-m = greedy + first (m-1) samples of the 16-sample run (_self16).
Reports dev and test; one-sided paired bootstrap hybrid > SC-17.
Usage: python -m scripts.sc17_compare <RES root> [...]"""
import os
import sys

from scripts import gate_explore as G
from scripts.hybrid_explore import hybrid, scm
from specpath.metrics import em

P = lambda v: 100 * sum(v) / len(v)
W = (1, 1, 1, 1.5)
for root in [r.rstrip("/") for r in sys.argv[1:]]:
    G.RES = root
    for split, names in (("dev", G.DEV), ("test", G.TEST)):
        for n in names:
            x = {c["id"]: (c, f, d) for c, f, d in G.load(n, "_xfam")}
            s4 = {c["id"]: d for c, f, d in G.load(n, "_self")}
            s16 = {i: r["drafts"] for i, r in G.L(f"{os.path.dirname(root)}/results_self16/{n}/specpath_nofallback.jsonl").items()}
            ids = [i for i in x if i in s4 and i in s16]
            gold = [x[i][0]["gold"] for i in ids]
            hy = [em(hybrid(*x[i], s4[i], *W), g) for i, g in zip(ids, gold)]
            sc = {m: [em(scm(*x[i], s16[i], m), g) for i, g in zip(ids, gold)] for m in (4, 8, 12, 16)}
            print(f"{root} {split} {n} (n={len(ids)}): SC-5/9/13/17 " + "/".join(f"{P(sc[m]):.1f}" for m in (4, 8, 12, 16))
                  + f" | SC+BSD-xfam {P(hy):.1f} || vs SC-17 {P(hy) - P(sc[16]):+.1f} p={G.boot([a - b for a, b in zip(hy, sc[16])]):.3f}")
