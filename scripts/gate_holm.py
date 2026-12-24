"""Holm correction for the frozen gate (BSD vs Abstain2Draft, standard drafter) over the 18 reader x test-set cells
of the six-reader sweep, on all outputs and on complete (non-truncated) reader outputs.
Exact one-sided paired bootstrap p-values (2,000 resamples, seed 0, as in gate_explore).
Usage: python -m scripts.gate_holm"""
from scripts import gate_explore as G
from specpath.metrics import em


def truncated(p):  # same test as scripts.truncation_check
    return '"reasoning"' in p or len(p) > 200


READERS = {"Mistral-7B": "runs/r2/results", "OLMo-3-7B": "runs/rd_olmo3_7b/results",
           "Falcon3-7B": "runs/rd_falcon3_7b/results", "Qwen2.5-7B": "runs/results",
           "Granite-4.2-8B": "runs/rd_granite42_8b_long/results", "Qwen2.5-14B": "runs/rd_qwen25_14b/results"}


def holm(cells, alpha=0.05):
    order = sorted(cells, key=lambda c: c[-1])
    m, keep = len(order), set()
    for i, c in enumerate(order):
        if c[-1] > alpha / (m - i):
            break
        keep.add(c[:2])
    return keep


def main():
    res = {"all": [], "complete": []}
    for name, path in READERS.items():
        G.RES = path
        for ds in G.TEST:
            rows = G.load(ds, "")
            for key, sub in (("all", rows), ("complete", [r for r in rows if not truncated(r[0]["reader"])])):
                a = [em(G.a2d(c, f, d), c["gold"]) for c, f, d in sub]
                b = [em(G.rule(c, f, d, *G.FIXED_RULE), c["gold"]) for c, f, d in sub]
                p = G.boot([x - y for x, y in zip(b, a)])
                res[key].append((name, ds.split("_")[0], 100 * (sum(b) - sum(a)) / len(sub), p))
    for key, cells in res.items():
        kept = holm(cells)
        print(f"== {key}: p<.05 in {sum(c[-1] < .05 for c in cells)}/18, p<.01 in {sum(c[-1] < .01 for c in cells)}/18,"
              f" Holm {len(kept)}/18")
        for c in cells:
            print(f"   {c[0]:15s} {c[1]:9s} {c[2]:+.1f}  p={c[3]:.4f}  {'HOLM' if c[:2] in kept else ''}")


if __name__ == "__main__":
    main()
