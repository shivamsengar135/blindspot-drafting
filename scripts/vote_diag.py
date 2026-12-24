"""Diagnostics for BSD-Vote (SC-5 + four full-evidence drafts, weights 1/1/0/1.5), offline, no tuning.
(1) Does rescue track the BSD-Vote gain over SC-5? Spearman rho over readers for rescue (standard subset drafts, as
    in the blind-spot table, and the full-evidence drafts BSD-Vote uses) and for mean reader EM.
(2) Truncation: BSD-Vote vs SC-5 recomputed on questions whose greedy reader output is complete.
(3) Overruling: how often BSD-Vote changes the SC-5 answer, fixes vs breaks, and how often it overrules a unanimous
    reader (greedy and all four samples agree).
Usage: WITH_QWEN3=1 python -m scripts.vote_diag > runs/vote_diag.txt"""
from scripts import gate_explore as G
from scripts.controls_offline import ROOTS
from scripts.fullev_extra import W, load
from scripts.hybrid_explore import hybrid, scm
from specpath.metrics import em, normalize

P = lambda v: 100 * sum(v) / len(v)


def truncated(p):  # same test as scripts.truncation_check
    return '"reasoning"' in p or len(p) > 200


def spearman(x, y):
    def rank(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for k in range(i, j + 1):
                r[o[k]] = (i + j) / 2
            i = j + 1
        return r
    a, b = rank(x), rank(y)
    n, ma, mb = len(x), sum(a) / len(a), sum(b) / len(b)
    cov = sum((p - ma) * (q - mb) for p, q in zip(a, b))
    return cov / (sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b)) ** 0.5


def main():
    stats = {}
    print("== per reader and test set: BSD-Vote vs SC-5 on all and on complete reader outputs; overruling")
    for r in ROOTS:
        gains, rd_em, resc_std, resc_fe, errs = [], [], [0, 0], [0, 0], 0
        ch = fx = br = un = un_fx = un_br = tot = 0
        for n in G.TEST:
            ids, fe, xf, base, s4 = load(r, n)
            rows = []
            for i in ids:
                c, f, d = fe[i]
                g = c["gold"]
                v = hybrid(*fe[i], s4[i], *W)
                s = scm(*xf[i], s4[i], 4)
                rows.append((i, c, em(v, g), em(s, g), v, s))
                # rescue/echo over non-abstaining reader errors (greedy answer)
                if not G.is_ab(c["reader"]) and not em(c["reader"], g):
                    errs += 1
                    resc_std[0] += any(em(x["answer"], g) for x in base[i][2])
                    resc_fe[0] += any(em(x["answer"], g) for x in d)
                # overruling of the reader's own majority (SC-5 answer)
                tot += 1
                if normalize(v) != normalize(s):
                    ch += 1
                    fx += em(v, g) and not em(s, g)
                    br += em(s, g) and not em(v, g)
                    votes = [c["reader"]] + [x["answer"] for x in s4[i][:4]]
                    if not G.is_ab(c["reader"]) and len({normalize(x) for x in votes}) == 1:
                        un += 1
                        un_fx += em(v, g) and not em(s, g)
                        un_br += em(s, g) and not em(v, g)
            a = [x[2] for x in rows]
            b = [x[3] for x in rows]
            keep = [x for x in rows if not truncated(x[1]["reader"])]
            ka, kb = [x[2] for x in keep], [x[3] for x in keep]
            p_all = G.boot([u - w for u, w in zip(a, b)])
            p_cl = G.boot([u - w for u, w in zip(ka, kb)])
            gains.append(P(a) - P(b))
            rd_em.append(P([em(x[1]["reader"], x[1]["gold"]) for x in rows]))
            print(f"   {r:15s} {n:14s} trunc {len(rows) - len(keep):3d} | all {P(a) - P(b):+.1f} p={p_all:.3f}"
                  f" | complete {P(ka) - P(kb):+.1f} p={p_cl:.3f}")
        stats[r] = dict(gain=sum(gains) / 3, em=sum(rd_em) / 3, rs=100 * resc_std[0] / errs, rf=100 * resc_fe[0] / errs)
        print(f"   {r:15s} overruling: changes {ch}/{tot} ({100 * ch / tot:.1f}%), fixes {fx}, breaks {br}, "
              f"precision {100 * fx / max(fx + br, 1):.0f}% | unanimous reader overruled {un} (fixes {un_fx}, breaks {un_br})")
    print("\n== reader summary: mean BSD-Vote gain over SC-5, mean reader EM, rescue (standard subset / full-evidence drafts)")
    for r, s in stats.items():
        print(f"   {r:15s} gain {s['gain']:+.2f} | reader EM {s['em']:.1f} | rescue std {s['rs']:.1f} | rescue fullev {s['rf']:.1f}")
    for label, rs in (("six readers", [r for r in stats if r != "Qwen3-8B"]), ("all readers", list(stats))):
        g = [stats[r]["gain"] for r in rs]
        print(f"   Spearman ({label}, n={len(rs)}): rescue std {spearman([stats[r]['rs'] for r in rs], g):+.2f} | "
              f"rescue fullev {spearman([stats[r]['rf'] for r in rs], g):+.2f} | reader EM "
              f"{spearman([stats[r]['em'] for r in rs], g):+.2f}")


if __name__ == "__main__":
    main()
