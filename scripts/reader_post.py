"""Offline post-processing for ONE reader (2026-12-10; written for Qwen3-8B, job 70, so that its numbers are ready
without internet). Frozen settings only, nothing is tuned here.
For the reader root R (runs/<root>, with results/, results_self16/, results_fullev/) prints, per test set:
  reader EM, truncated outputs; A2D; BSD with standard / cross-family / full-evidence drafts (frozen gate (1,0,cot)),
  p vs A2D, and the clean-subset gain (non-truncated outputs);
  SC-5, self-drafting, SC-5 + BSD (xfam, 1/1/1/1.5), SC-5 + full-evidence drafts (1/1/0/1.5), p vs SC-5; SC-17;
  blind-spot statistics of the standard drafter (non-abstaining reader errors: rescue, echo; agree).
Usage: python -m scripts.reader_post runs/rd_qwen3_8b "Qwen3-8B" """
import json
import os
import sys

from scripts import gate_explore as G
from scripts.hybrid_explore import hybrid, scm
from specpath.metrics import em, normalize


def truncated(p):  # same test as scripts/truncation_check.py (importing it would run its whole report)
    return '"reasoning"' in p or len(p) > 200


POOL = {"err": 0, "resc": 0, "echo": 0, "ok": 0, "agree": 0}

P = lambda v: 100 * sum(v) / max(len(v), 1)
W_HEAD, W_FULL = (1, 1, 1, 1.5), (1, 1, 0, 1.5)
root, name = sys.argv[1].rstrip("/"), (sys.argv[2] if len(sys.argv) > 2 else sys.argv[1])
G.RES = f"{root}/results"


def get(n, tag):
    return {c["id"]: (c, f, d) for c, f, d in G.load(n, tag)} if os.path.exists(f"{G.RES}/{n}/choose{tag}.jsonl") else {}


def s16(n):
    p = f"{root}/results_self16/{n}/specpath_nofallback.jsonl"
    return {i: r["drafts"] for i, r in G.L(p).items()} if os.path.exists(p) else {}


def pv(a, b):
    return G.boot([x - y for x, y in zip(a, b)])


print(f"== {name} ({root}), frozen settings")
for split, names in (("DEV", G.DEV), ("TEST", G.TEST)):
    for n in names:
        std, xf, fe, sf, S16 = get(n, ""), get(n, "_xfam"), get(n, "_fullev"), get(n, "_self"), s16(n)
        if not std:
            print(f"   {split} {n}: no results");
            continue
        ids = list(std)
        gold = {i: std[i][0]["gold"] for i in ids}
        rd = [em(std[i][0]["reader"], gold[i]) for i in ids]
        tr = sum(truncated(std[i][0]["reader"]) for i in ids)
        a2d = [em(G.a2d(*std[i]), gold[i]) for i in ids]
        line = f"   {split} {n:18s} n={len(ids)} reader {P(rd):.1f} trunc {tr} | A2D {P(a2d):.1f}"
        for lab, src in (("BSD", std), ("BSDxfam", xf), ("BSDfull", fe)):
            if all(i in src for i in ids):
                b = [em(G.rule(*src[i], *G.FIXED_RULE), gold[i]) for i in ids]
                line += f" | {lab} {P(b):.1f} ({P(b) - P(a2d):+.1f}, p={pv(b, a2d):.3f})"
        print(line)
        if split == "DEV":
            continue
        # clean-subset gain (standard drafter)
        keep = [k for k, i in enumerate(ids) if not truncated(std[i][0]["reader"])]
        b = [em(G.rule(*std[ids[k]], *G.FIXED_RULE), gold[ids[k]]) for k in keep]
        a = [a2d[k] for k in keep]
        print(f"      clean subset (n={len(keep)}): BSD-A2D {P(b) - P(a):+.1f} p={pv(b, a):.3f}")
        if sf and xf and all(i in sf and i in xf for i in ids):
            smp = {i: sf[i][2] for i in ids}
            sc5 = [em(scm(*xf[i], smp[i], 4), gold[i]) for i in ids]
            sd = [em(G.rule(*sf[i], *G.FIXED_RULE), gold[i]) for i in ids]
            hd = [em(hybrid(*xf[i], smp[i], *W_HEAD), gold[i]) for i in ids]
            line = (f"      SC-5 {P(sc5):.1f} | self-drafting {P(sd):.1f} | SC-5+BSD {P(hd):.1f} "
                    f"({P(hd) - P(sc5):+.1f}, p={pv(hd, sc5):.3f})")
            if fe and all(i in fe for i in ids):
                fv = [em(hybrid(*fe[i], smp[i], *W_FULL), gold[i]) for i in ids]
                line += f" | SC-5+full-ev {P(fv):.1f} ({P(fv) - P(sc5):+.1f}, p={pv(fv, sc5):.3f})"
                if S16 and all(i in S16 for i in ids):
                    s17 = [em(scm(*xf[i], S16[i], 16), gold[i]) for i in ids]
                    line += (f" | SC-17 {P(s17):.1f}; full-ev - SC-17 {P(fv) - P(s17):+.1f} "
                             f"p(>)={pv(fv, s17):.3f} p(<)={pv(s17, fv):.3f}")
            print(line)
        # blind-spot statistics, standard drafter: non-abstaining reader errors
        err = [i for i in ids if not G.is_ab(std[i][0]["reader"]) and not em(std[i][0]["reader"], gold[i])]
        ok = [i for i in ids if em(std[i][0]["reader"], gold[i])]
        da = lambda i: [x["answer"] for x in std[i][2]]
        resc = sum(any(em(d, gold[i]) for d in da(i)) for i in err)
        echo = sum(any(normalize(d) == normalize(std[i][0]["reader"]) for d in da(i)) for i in err)
        agree = sum(any(normalize(d) == normalize(std[i][0]["reader"]) for d in da(i)) for i in ok)
        for k, v in (("err", len(err)), ("resc", resc), ("echo", echo), ("ok", len(ok)), ("agree", agree)):
            POOL[k] += v
        print(f"      blind spots: errors {len(err)} rescue {P([1] * resc + [0] * (len(err) - resc)):.1f}% "
              f"echo {P([1] * echo + [0] * (len(err) - echo)):.1f}% agree {P([1] * agree + [0] * (len(ok) - agree)):.1f}%")
dev = [(n, get(n, "")) for n in G.DEV]
if all(d for _, d in dev):
    rows = [x for _, d in dev for x in d.values()]
    out = f"   dev grid (Table I format, pooled dev EM, standard drafter, n={len(rows)}): A2D {P([em(G.a2d(*x), x[0]['gold']) for x in rows]):.1f}"
    for k, j in ((1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2), (3, 0), (3, 1), (3, 2)):
        out += f" | ({k},{j}) {P([em(G.rule(*x, k, j, 'cot'), x[0]['gold']) for x in rows]):.1f}"
    print(out)
if POOL["err"]:
    print(f"   blind spots pooled (Table VIII format): errors {POOL['err']} rescue {100 * POOL['resc'] / POOL['err']:.1f} "
          f"echo {100 * POOL['echo'] / POOL['err']:.1f} agree {100 * POOL['agree'] / max(POOL['ok'], 1):.1f}")
for n in G.TEST:
    sp = f"{root}/results/{n}/summary.json"
    if os.path.exists(sp):
        print(f"   summary {n}: {json.dumps(json.load(open(sp)).get('results', {}))[:300]}")
