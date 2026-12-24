"""Reviewer controls for SC-5 + BSD (2026-12-07, TASLP revision; offline, no new generation).
(A) Sampling-seed robustness: the 16-sample runs (_self16) give 4 disjoint sets of 4 samples; SC-5 and the frozen
    hybrid (weights 1/1/1/1.5, xfam drafts) are recomputed with each set -> mean, sd, worst-case gain.
(B) "Is it just ensembling?" controls, vote WITHOUT the MC-CoT choice so that only the added voters differ:
      SC-5 + 4 BSD drafts (xfam, evidence subsets)
      SC-5 + 4 answers of a second 7B reader of another family (its greedy + 3 samples; partner chosen on dev)
      SC-5 + 4 full-evidence drafts of the same 3B drafter (if results_fullev exists; job 67b)
    the added-voter weight is chosen per variant on DEV summed over the readers; TEST printed once.
(C) Holm-Bonferroni correction of the 18 one-sided p values (frozen hybrid vs SC-5, 6 readers x 3 test sets).
Usage: python -m scripts.controls_offline > runs/controls_offline.txt"""
import os

from scripts import gate_explore as G
from scripts.hybrid_explore import hybrid, scm, wvote
from specpath.metrics import em

P = lambda v: 100 * sum(v) / len(v)
W = (1, 1, 1, 1.5)
ROOTS = {"Qwen2.5-7B": "runs", "Mistral-7B": "runs/r2", "Falcon3-7B": "runs/rd_falcon3_7b",
         "OLMo-3-7B": "runs/rd_olmo3_7b", "Granite-4.2-8B": "runs/rd_granite42_8b_long",
         "Qwen2.5-14B": "runs/rd_qwen25_14b"}
FAM = {"Qwen2.5-7B": "qwen", "Qwen2.5-14B": "qwen", "Mistral-7B": "mistral", "Falcon3-7B": "falcon",
       "OLMo-3-7B": "olmo", "Granite-4.2-8B": "granite", "Qwen3-8B": "qwen"}
if os.environ.get("WITH_QWEN3"):  # seventh reader (job 70, 2026-12-11); off by default so old outputs reproduce
    ROOTS["Qwen3-8B"] = "runs/rd_qwen3_8b"
SEVEN_B = ["Qwen2.5-7B", "Mistral-7B", "Falcon3-7B", "OLMo-3-7B"]
MAIN3 = ["Qwen2.5-7B", "Mistral-7B", "Qwen2.5-14B"]


def load(reader, n):
    G.RES = f"{ROOTS[reader]}/results"
    x = {c["id"]: (c, f, d) for c, f, d in G.load(n, "_xfam")}
    s4 = {c["id"]: d for c, f, d in G.load(n, "_self")}
    return x, s4


def jl(path):
    return {i: r["drafts"] for i, r in G.L(path).items()} if os.path.exists(path) else None


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def part_a():
    print("== (A) sampling-seed robustness: 4 disjoint 4-sample sets from the 16-sample run (test EM)")
    for r in MAIN3:
        for n in G.TEST:
            x, _ = load(r, n)
            s16 = jl(f"{ROOTS[r]}/results_self16/{n}/specpath_nofallback.jsonl")
            ids = [i for i in x if i in s16]
            gold = [x[i][0]["gold"] for i in ids]
            sc, hy, gains, ps = [], [], [], []
            for k in range(4):
                grp = {i: s16[i][4 * k:4 * k + 4] for i in ids}
                a = [em(scm(*x[i], grp[i], 4), g) for i, g in zip(ids, gold)]
                b = [em(hybrid(*x[i], grp[i], *W), g) for i, g in zip(ids, gold)]
                sc.append(P(a)); hy.append(P(b)); gains.append(P(b) - P(a))
                ps.append(G.boot([u - v for u, v in zip(b, a)]))
            m = lambda v: sum(v) / len(v)
            sd = lambda v: (sum((t - m(v)) ** 2 for t in v) / (len(v) - 1)) ** .5
            print(f"   {r:12s} {n:14s} SC-5 {m(sc):.1f}+-{sd(sc):.1f} | SC-5+BSD {m(hy):.1f}+-{sd(hy):.1f} | "
                  f"gain {m(gains):+.1f} (min {min(gains):+.1f}, max {max(gains):+.1f}); p per set "
                  + "/".join(f"{p:.3f}" for p in ps))


def vote(c, smp, extra, w):
    r = wvote([(c["reader"], 1)] + [(a["answer"], 1) for a in smp] + [(a, w) for a in extra], c["reader"])
    return r if r is not None else c["reader"]


def part_b():
    print("\n== (B) what do the 4 added voters contribute? (vote without the MC-CoT choice; weight w on dev)")
    WS = (0.5, 1, 1.5, 2)
    data = {}
    for r in MAIN3:
        for split, names in (("dev", G.DEV), ("test", G.TEST)):
            for n in names:
                x, s4 = load(r, n)
                ids = [i for i in x if i in s4]
                bsd = {i: [d["answer"] for d in x[i][2]] for i in ids}
                full = jl(f"{ROOTS[r]}/results_fullev/{n}/specpath_nofallback.jsonl")
                partners = {}
                for p in SEVEN_B:
                    if FAM[p] == FAM[r]:
                        continue
                    px, ps4 = load(p, n)
                    partners[p] = {i: [px[i][0]["reader"]] + [d["answer"] for d in ps4[i][:3]]
                                   for i in ids if i in px and i in ps4}
                data[(r, split, n)] = (x, s4, ids, bsd, full, partners)
    variants = {"BSD drafts (subsets)": lambda D, i: D[3].get(i)}
    if all(D[4] is not None for D in data.values()):
        variants["3B full-evidence drafts"] = lambda D, i: [a["answer"] for a in D[4][i]] if i in D[4] else None
    for p in SEVEN_B:
        if all(p in D[5] for D in data.values()):
            variants[f"2nd 7B: {p}"] = (lambda p: lambda D, i: D[5][p].get(i))(p)

    def score(fn, w, split):
        tot = 0
        for (r, s, n), D in data.items():
            if s != split:
                continue
            x, s4, ids = D[0], D[1], D[2]
            for i in ids:
                ex = fn(D, i)
                if ex is not None:
                    tot += em(vote(x[i][0], s4[i], ex, w), x[i][0]["gold"])
        return tot

    best = {}
    for name, fn in variants.items():
        best[name] = max(WS, key=lambda w: score(fn, w, "dev"))
        print(f"   dev-chosen weight for {name:28s}: {best[name]} (dev correct {score(fn, best[name], 'dev')})")
    # partner for the "second 7B" control: the best on dev among those available for every reader
    sev = [k for k in variants if k.startswith("2nd 7B")]
    if sev:
        pb = max(sev, key=lambda k: score(variants[k], best[k], "dev"))
        print(f"   best second-7B partner on dev: {pb}")
    print("   TEST EM (SC-5 | +BSD drafts | +3B full-evidence | +2nd 7B best | per-partner ...), p = +BSD > other")
    for r in MAIN3:
        for n in G.TEST:
            x, s4, ids, bsd, full, partners = data[(r, "test", n)]
            D = data[(r, "test", n)]
            common = [i for i in ids if all(fn(D, i) is not None for fn in variants.values())]
            gold = [x[i][0]["gold"] for i in common]
            sc5 = [em(vote(x[i][0], s4[i], [], 0), g) for i, g in zip(common, gold)]
            res = {k: [em(vote(x[i][0], s4[i], fn(D, i), best[k]), g) for i, g in zip(common, gold)]
                   for k, fn in variants.items()}
            b = res["BSD drafts (subsets)"]
            line = f"   {r:12s} {n:14s} n={len(common)} SC-5 {P(sc5):.1f}"
            for k, v in res.items():
                line += f" | {k} {P(v):.1f}"
                if k != "BSD drafts (subsets)":
                    line += f" (BSD-this {P(b) - P(v):+.1f}, p={G.boot([u - t for u, t in zip(b, v)]):.3f})"
            print(line)
            # full-evidence drafts (the BSD-Vote drafts) against the dev-chosen second 7B reader (added 2026-12-24)
            if sev and "3B full-evidence drafts" in res:
                fu, sv = res["3B full-evidence drafts"], res[pb]
                print(f"      full-evidence vs {pb}: {P(fu) - P(sv):+.1f} EM, "
                      f"p(full > 7B)={G.boot([u - t for u, t in zip(fu, sv)]):.3f}")


def part_c():
    print("\n== (C) Holm correction, frozen SC-5 + BSD vs SC-5 (18 one-sided tests)")
    cells = []
    for r in ROOTS:
        for n in G.TEST:
            x, s4 = load(r, n)
            ids = [i for i in x if i in s4]
            gold = [x[i][0]["gold"] for i in ids]
            hy = [em(hybrid(*x[i], s4[i], *W), g) for i, g in zip(ids, gold)]
            sc = [em(scm(*x[i], s4[i], 4), g) for i, g in zip(ids, gold)]
            cells.append((r, n, P(hy) - P(sc), G.boot([a - b for a, b in zip(hy, sc)])))
    adj = holm([c[3] for c in cells])
    for (r, n, d, p), q in zip(cells, adj):
        print(f"   {r:14s} {n:14s} {d:+5.1f} p={p:.3f} holm={q:.3f}{' *' if q < .05 else ''}")
    print(f"   significant after Holm (alpha .05): {sum(q < .05 for q in adj)}/18; raw p<.05: {sum(c[3] < .05 for c in cells)}/18")


if __name__ == "__main__":
    part_a()
    part_b()
    part_c()
