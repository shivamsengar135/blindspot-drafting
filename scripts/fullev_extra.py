"""TASLP (2026-12-09; offline, after jobs/69_fullev_gated.sh and scripts/fullev_gated.py). Follow-up numbers for the
SC-5 + full-evidence drafts vote that development data adopted over the reported SC-5 + BSD (weights 1/1/0/1.5, i.e.
greedy 1, four samples 1, no MC-CoT vote, four full-evidence drafts 1.5; chosen by scripts/fullev_gated.py, part B).
No tuning happens here; everything is computed for the fixed weights.
(1) Holm correction of the 18 one-sided tests vs SC-5; how often the vote falls back to the gated rule (all voters
    abstain), which is the only case that needs the MC-CoT call.
(2) Against SC-17 (16-sample run) for the three readers that have it, one-sided both ways.
(3) Sampling-seed robustness: four disjoint 4-sample sets from the 16-sample run.
(4) Extra reader-equivalent tokens per question (prompt counted once per request; 3B tokens x 3/7 or 3/14).
(5) Holm counts for the frozen gate with full-evidence drafts and with subset (xfam) drafts, both vs Abstain2Draft.
Usage: python -m scripts.fullev_extra > runs/fullev_extra.txt"""
import json

from scripts import gate_explore as G
from scripts.controls_offline import MAIN3, ROOTS, holm, jl
from scripts.hybrid_explore import hybrid, scm, wvote
from specpath.metrics import em

P = lambda v: 100 * sum(v) / len(v)
W = (1, 1, 0, 1.5)
WT = {r: (3 / 14 if "14B" in r else 3 / 8 if r == "Qwen3-8B" else 3 / 7) for r in ROOTS}


def load(r, n):
    G.RES = f"{ROOTS[r]}/results"
    fe = {c["id"]: (c, f, d) for c, f, d in G.load(n, "_fullev")}
    xf = {c["id"]: (c, f, d) for c, f, d in G.load(n, "_xfam")}
    base = {c["id"]: (c, f, d) for c, f, d in G.load(n, "")}
    s4 = {c["id"]: d for c, f, d in G.load(n, "_self")}
    ids = [i for i in fe if i in xf and i in base and i in s4]
    return ids, fe, xf, base, s4


def fell_back(c, smp, d):
    items = [(c["reader"], W[0])] + [(x["answer"], W[1]) for x in smp] + [(x["answer"], W[3]) for x in d]
    return wvote(items, c["reader"]) is None


def main():
    print(f"== (1) SC-5 + full-evidence drafts {W} vs SC-5, Holm over 18 tests")
    cells, fb, tot = [], 0, 0
    for r in ROOTS:
        for n in G.TEST:
            ids, fe, xf, base, s4 = load(r, n)
            gold = [fe[i][0]["gold"] for i in ids]
            hv = [em(hybrid(*fe[i], s4[i], *W), g) for i, g in zip(ids, gold)]
            sc = [em(scm(*xf[i], s4[i], 4), g) for i, g in zip(ids, gold)]
            fb += sum(fell_back(fe[i][0], s4[i], fe[i][2]) for i in ids)
            tot += len(ids)
            cells.append((r, n, P(sc), P(hv), G.boot([a - b for a, b in zip(hv, sc)])))
    adj = holm([c[4] for c in cells])
    for (r, n, s, h, p), q in zip(cells, adj):
        print(f"   {r:14s} {n:14s} SC-5 {s:.1f} | vote {h:.1f} | {h - s:+.1f} p={p:.3f} holm={q:.3f}{' *' if q < .05 else ''}")
    N = len(cells)
    print(f"   positive {sum(c[3] > c[2] for c in cells)}/{N}, ties {sum(abs(c[3] - c[2]) < .05 for c in cells)}, "
          f"raw p<.05 {sum(c[4] < .05 for c in cells)}/{N}, p<.01 {sum(c[4] < .01 for c in cells)}/{N}, "
          f"Holm {sum(q < .05 for q in adj)}/{N}")
    # SC-5 + BSD (subset drafts, MC-CoT vote; weights 1/1/1/1.5) vs SC-5, and the adopted vote vs SC-5 + BSD
    ph, pw, cmp_ = [], [], []
    for r in ROOTS:
        for n in G.TEST:
            ids, fe, xf, base, s4 = load(r, n)
            gold = [fe[i][0]["gold"] for i in ids]
            hb = [em(hybrid(*xf[i], s4[i], 1, 1, 1, 1.5), g) for i, g in zip(ids, gold)]
            hv = [em(hybrid(*fe[i], s4[i], *W), g) for i, g in zip(ids, gold)]
            sc = [em(scm(*xf[i], s4[i], 4), g) for i, g in zip(ids, gold)]
            ph.append(G.boot([a - b for a, b in zip(hb, sc)]))
            pw.append(P(hb) > P(sc))
            cmp_.append((P(hv) - P(hb), G.boot([a - b for a, b in zip(hv, hb)])))
    print(f"   SC-5 + BSD vs SC-5: positive {sum(pw)}/{N}, raw p<.05 {sum(p < .05 for p in ph)}/{N}, "
          f"Holm {sum(q < .05 for q in holm(ph))}/{N}")
    print(f"   vote vs SC-5 + BSD: >= in {sum(d >= -0.05 for d, _ in cmp_)}/{N}, better p<.05 in "
          f"{sum(p < .05 for _, p in cmp_)}/{N}")
    print(f"   fallback to the gated rule (all voters abstain): {fb}/{tot} = {100 * fb / tot:.2f}% of test questions")

    print("\n== (2) vs SC-17 (greedy + 16 samples), one-sided both ways")
    print("\n== (3) seed robustness: 4 disjoint 4-sample sets (gain over SC-5 with the same set)")
    print("\n== (4) extra reader-equivalent tokens per question (k): SC-5, SC-17, this vote")
    for r in MAIN3 + [r for r in ROOTS if r == "Qwen3-8B"]:
        for n in G.TEST:
            ids, fe, xf, base, s4 = load(r, n)
            s16 = jl(f"{ROOTS[r]}/results_self16/{n}/specpath_nofallback.jsonl")
            ids = [i for i in ids if i in s16]
            gold = [fe[i][0]["gold"] for i in ids]
            hv = [em(hybrid(*fe[i], s4[i], *W), g) for i, g in zip(ids, gold)]
            s17 = [em(scm(*xf[i], s16[i], 16), g) for i, g in zip(ids, gold)]
            d = [a - b for a, b in zip(hv, s17)]
            print(f"   (2) {r:12s} {n:14s} SC-17 {P(s17):.1f} | vote {P(hv):.1f} | {P(hv) - P(s17):+.1f} "
                  f"p(vote>SC17)={G.boot(d):.3f} p(SC17>vote)={G.boot([-x for x in d]):.3f}")
            gains, ps = [], []
            for k in range(4):
                grp = {i: s16[i][4 * k:4 * k + 4] for i in ids}
                a = [em(scm(*xf[i], grp[i], 4), g) for i, g in zip(ids, gold)]
                b = [em(hybrid(*fe[i], grp[i], *W), g) for i, g in zip(ids, gold)]
                gains.append(P(b) - P(a))
                ps.append(G.boot([u - v for u, v in zip(b, a)]))
            print(f"   (3) {r:12s} {n:14s} gain min {min(gains):+.1f} max {max(gains):+.1f}; p per set "
                  + "/".join(f"{p:.3f}" for p in ps))
            S = json.load(open(f"{ROOTS[r]}/results_self16/{n}/summary.json"))
            F = json.load(open(f"{ROOTS[r]}/results_fullev/{n}/summary.json"))
            t5 = (S["prompt_tokens_per_q"] + S["gen_tokens_per_q"] / 16 * 4) / 1000
            t17 = (S["prompt_tokens_per_q"] + S["gen_tokens_per_q"]) / 1000
            tv = t5 + (F["prompt_tokens_per_q"] + F["gen_tokens_per_q"]) * WT[r] / 1000
            print(f"   (4) {r:12s} {n:14s} SC-5 {t5:.2f} | SC-17 {t17:.2f} | vote {tv:.2f} "
                  f"(3B tokens {(F['prompt_tokens_per_q'] + F['gen_tokens_per_q']) / 1000:.2f}k)")

    print("\n== (5) frozen gate vs Abstain2Draft, Holm over 18 tests: full-evidence drafts | subset (xfam) drafts")
    for tag in ("_fullev", "_xfam"):
        ps, ds = [], []
        for r in ROOTS:
            for n in G.TEST:
                ids, fe, xf, base, s4 = load(r, n)
                o = fe if tag == "_fullev" else xf
                gold = [fe[i][0]["gold"] for i in ids]
                a = [em(G.a2d(*base[i]), g) for i, g in zip(ids, gold)]
                b = [em(G.rule(*o[i], *G.FIXED_RULE), g) for i, g in zip(ids, gold)]
                ps.append(G.boot([u - v for u, v in zip(b, a)]))
                ds.append(P(b) - P(a))
        adj, N = holm(ps), len(ps)
        print(f"   {tag:8s} mean gain {sum(ds) / N:+.2f} EM, range {min(ds):+.1f} to {max(ds):+.1f}; positive "
              f"{sum(x > 0 for x in ds)}/{N}; raw p<.05 {sum(p < .05 for p in ps)}/{N}; Holm {sum(q < .05 for q in adj)}/{N}")


if __name__ == "__main__":
    main()
