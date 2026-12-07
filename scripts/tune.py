"""Tune SpecPath's score weights and fallback threshold on a DEV results dir, offline (no GPU):
every draft's conf / p_yes / struct / agree is logged, and the fallback answer is PathRAG's.
Example: python -m scripts.tune --results runs/results/2wiki_300_o1000 --out configs/tuned.json"""
import argparse
import itertools
import json
import math
import os

from specpath.metrics import em, f1


def _log(x):
    return math.log(max(x, 1e-6))


def evaluate(rows, fb, w, tau):
    e = f = n_fb = 0.0
    for r in rows:
        best = max(r["drafts"], key=lambda d: w[0] * _log(d["conf"]) + w[1] * _log(d["p_yes"])
                   + w[2] * _log(d["struct"]) + w[3] * _log(d["agree"])) if r["drafts"] else None
        s = (w[0] * _log(best["conf"]) + w[1] * _log(best["p_yes"]) + w[2] * _log(best["struct"])
             + w[3] * _log(best["agree"])) if best else -1e9
        use_fb = best is None or s < tau
        pred = fb[r["id"]] if use_fb else best["answer"]
        n_fb += use_fb
        e += em(pred, r["gold"])
        f += f1(pred, r["gold"])
    n = len(rows)
    return 100 * e / n, 100 * f / n, 100 * n_fb / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default="configs/tuned.json")
    ap.add_argument("--max-fallback", type=float, default=100.0, help="cap on fallback %% (cost constraint)")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(f"{a.results}/specpath.jsonl", encoding="utf-8")]
    fbfile = f"{a.results}/chainrag.jsonl" if os.path.exists(f"{a.results}/chainrag.jsonl") else f"{a.results}/pathrag.jsonl"
    fb = {json.loads(l)["id"]: json.loads(l)["pred"] for l in open(fbfile, encoding="utf-8")}
    pr_em = 100 * sum(em(fb[r["id"]], r["gold"]) for r in rows) / len(rows)
    grid = itertools.product([0, 0.5, 1], [0, 0.5, 1, 2], [0, 0.5, 1, 2], [0, 0.5, 1, 2])
    taus = [-1e9] + [-x / 4 for x in range(0, 61)] + [1e9]  # 1e9 = always fall back
    best = None
    frontier = {}
    for w in grid:
        for tau in taus:
            e, f, fbr = evaluate(rows, fb, w, tau)
            if fbr > a.max_fallback:
                continue
            key = (round(e, 1), -fbr)
            if best is None or key > best[0]:
                best = (key, w, tau, e, f, fbr)
            b = int(fbr // 10) * 10
            if e > frontier.get(b, (0,))[0]:
                frontier[b] = (e, w, tau)
    _, w, tau, e, f, fbr = best
    cfg = {"w_conf": w[0], "w_pyes": w[1], "w_struct": w[2], "w_vote": w[3], "tau": tau if abs(tau) < 1e8 else (-1e6 if tau < 0 else 1e6)}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(cfg, open(a.out, "w"), indent=2)
    print(f"dev n={len(rows)} | {os.path.basename(fbfile)} (always fallback) EM {pr_em:.1f}")
    print(f"best: EM {e:.1f} F1 {f:.1f} fallback {fbr:.0f}% -> {cfg}  saved {a.out}")
    print("EM vs fallback-rate frontier:")
    for b in sorted(frontier):
        print(f"  fallback {b:3d}-{b + 9}%: EM {frontier[b][0]:.1f}  w={frontier[b][1]} tau={frontier[b][2]}")


if __name__ == "__main__":
    main()
