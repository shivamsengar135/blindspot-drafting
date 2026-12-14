"""TASLP (2026-12-08; offline, after jobs/69_fullev_gated.sh). Full-evidence drafts (same cross-family 3B drafter, four
sampled drafts that all read the reader's full evidence) in the GATED rule and in SC-5 + drafts.

(A) Frozen gate (1,0,cot) with full-evidence drafts (tag _fullev) vs subset drafts (_xfam) and vs Abstain2Draft, test EM
    per reader and set, one-sided paired bootstrap p; dev totals.
(B) SC-5 + drafts with the MC-CoT choice: ONE weight setting for the full-evidence variant is chosen on dev summed over
    the readers that have it (same 48-point grid as hybrid_explore). It is adopted only if its dev total beats the
    reported SC-5 + BSD (xfam, weights 1/1/1/1.5) on the same readers. Test is printed once either way.
Usage: python -m scripts.fullev_gated"""
import os

from scripts import gate_explore as G
from scripts.controls_offline import ROOTS as R6
from scripts.hybrid_explore import GRID, hybrid, scm
from specpath.metrics import em

ROOTS = dict(R6)
if os.path.isdir("runs/rd_qwen3_8b/results"):
    ROOTS["Qwen3-8B"] = "runs/rd_qwen3_8b"
P = lambda v: 100 * sum(v) / len(v)
W_HEAD = (1, 1, 1, 1.5)


def have(root, tag):
    return all(os.path.exists(f"{root}/results/{n}/choose{tag}.jsonl") for n in G.DEV + G.TEST)


def rows(root, n):
    G.RES = f"{root}/results"
    out = {}
    for tag in ("", "_xfam", "_fullev", "_self"):
        out[tag] = {c["id"]: (c, f, d) for c, f, d in G.load(n, tag)}
    ids = [i for i in out["_fullev"] if all(i in out[t] for t in out)]
    return ids, out


def part_a(readers):
    print("== (A) frozen gate (1,0,cot): full-evidence drafts vs subset (xfam) drafts vs A2D")
    for r in readers:
        dev = {"a2d": 0, "xfam": 0, "fullev": 0}
        for n in G.DEV:
            ids, o = rows(ROOTS[r], n)
            for i in ids:
                g = o[""][i][0]["gold"]
                dev["a2d"] += em(G.a2d(*o[""][i]), g)
                dev["xfam"] += em(G.rule(*o["_xfam"][i], *G.FIXED_RULE), g)
                dev["fullev"] += em(G.rule(*o["_fullev"][i], *G.FIXED_RULE), g)
        print(f"   {r:14s} DEV correct: A2D {dev['a2d']} | BSD subset {dev['xfam']} | BSD full-evidence {dev['fullev']}")
        for n in G.TEST:
            ids, o = rows(ROOTS[r], n)
            gold = [o[""][i][0]["gold"] for i in ids]
            a = [em(G.a2d(*o[""][i]), g) for i, g in zip(ids, gold)]
            x = [em(G.rule(*o["_xfam"][i], *G.FIXED_RULE), g) for i, g in zip(ids, gold)]
            fe = [em(G.rule(*o["_fullev"][i], *G.FIXED_RULE), g) for i, g in zip(ids, gold)]
            print(f"   {r:14s} {n:14s} n={len(ids)} A2D {P(a):.1f} | subset {P(x):.1f} | full {P(fe):.1f} | "
                  f"full-A2D {P(fe) - P(a):+.1f} p={G.boot([u - v for u, v in zip(fe, a)]):.3f} | "
                  f"full-subset {P(fe) - P(x):+.1f} p(full>subset)={G.boot([u - v for u, v in zip(fe, x)]):.3f} "
                  f"p(subset>full)={G.boot([v - u for u, v in zip(fe, x)]):.3f}")


def part_b(readers):
    print("\n== (B) SC-5 + drafts with MC-CoT choice: full-evidence variant chosen on dev")
    data = {}
    for r in readers:
        for split, names in (("dev", G.DEV), ("test", G.TEST)):
            for n in names:
                ids, o = rows(ROOTS[r], n)
                data[(r, split, n)] = (ids, o)

    def score(tag, w, split):
        t = 0
        for (r, s, n), (ids, o) in data.items():
            if s == split:
                t += sum(em(hybrid(*o[tag][i], o["_self"][i][2], *w), o[""][i][0]["gold"]) for i in ids)
        return t

    best = max(GRID, key=lambda w: (score("_fullev", w, "dev"), -w[2], -w[3]))
    head, full = score("_xfam", W_HEAD, "dev"), score("_fullev", best, "dev")
    adopt = full > head
    print(f"   readers: {', '.join(readers)}")
    print(f"   DEV correct: reported SC-5 + BSD (subset, {W_HEAD}) {head} | full-evidence best {best} {full} -> "
          f"{'ADOPT full-evidence variant' if adopt else 'keep reported method'}")
    print("   TEST EM (SC-5 | reported SC-5+BSD | full-evidence variant), p one-sided")
    for r in readers:
        for n in G.TEST:
            ids, o = data[(r, "test", n)]
            gold = [o[""][i][0]["gold"] for i in ids]
            sc = [em(scm(*o["_xfam"][i], o["_self"][i][2], 4), g) for i, g in zip(ids, gold)]
            hd = [em(hybrid(*o["_xfam"][i], o["_self"][i][2], *W_HEAD), g) for i, g in zip(ids, gold)]
            fv = [em(hybrid(*o["_fullev"][i], o["_self"][i][2], *best), g) for i, g in zip(ids, gold)]
            print(f"   {r:14s} {n:14s} SC-5 {P(sc):.1f} | reported {P(hd):.1f} | full {P(fv):.1f} | "
                  f"full-SC5 {P(fv) - P(sc):+.1f} p={G.boot([u - v for u, v in zip(fv, sc)]):.3f} | "
                  f"full-reported {P(fv) - P(hd):+.1f} p={G.boot([u - v for u, v in zip(fv, hd)]):.3f}")


if __name__ == "__main__":
    readers = [r for r, root in ROOTS.items() if have(root, "_fullev") and have(root, "_xfam") and have(root, "_self")]
    missing = [r for r in ROOTS if r not in readers]
    if missing:
        print("   (skipped, files missing:", ", ".join(missing), ")")
    part_a(readers)
    part_b(readers)
