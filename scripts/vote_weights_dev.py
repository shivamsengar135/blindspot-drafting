"""Sensitivity of the BSD-Vote weights on DEVELOPMENT data only (no test numbers): development correct answers,
summed over the six development readers, for every setting of the 48-point grid used in scripts/fullev_gated.py.
--wide also scores draft weights 2, 2.5, 3 and 4 (added 2026-12-24, after a reviewer noted that the optimum sat
at the grid's largest draft weight, 1.5); still development data only.
Usage: python -m scripts.vote_weights_dev [--wide] > runs/vote_weights_dev[_wide].txt"""
import sys

from scripts import gate_explore as G
from scripts.fullev_gated import ROOTS, rows
from scripts.hybrid_explore import GRID, hybrid
from specpath.metrics import em

READERS = ["Qwen2.5-7B", "Mistral-7B", "Falcon3-7B", "OLMo-3-7B", "Granite-4.2-8B", "Qwen2.5-14B"]
WIDE = [(wr, ws, wc, wd) for wr in (1, 1.5, 2) for ws in (1,) for wc in (0, 1, 2, 3) for wd in (2, 2.5, 3, 4)]


def main():
    grid = GRID + (WIDE if "--wide" in sys.argv else [])
    data = [rows(ROOTS[r], n) for r in READERS for n in G.DEV]
    score = {w: sum(em(hybrid(*o["_fullev"][i], o["_self"][i][2], *w), o[""][i][0]["gold"])
                    for ids, o in data for i in ids) for w in grid}
    top = sorted(grid, key=lambda w: -score[w])
    print(f"weights (reader, samples, MC-CoT, drafts): development correct, six readers ({len(grid)} settings)")
    for w in top[:10]:
        print(f"   {w}: {score[w]:.0f}")
    print(f"   worst: {top[-1]}: {score[top[-1]]:.0f}; settings within 10 of the best: "
          f"{sum(score[w] >= score[top[0]] - 10 for w in grid)}/{len(grid)}")
    for wd in sorted({w[3] for w in grid}):
        best = max((w for w in grid if w[3] == wd), key=lambda w: score[w])
        print(f"   best with draft weight {wd}: {best} {score[best]:.0f}")


if __name__ == "__main__":
    main()
