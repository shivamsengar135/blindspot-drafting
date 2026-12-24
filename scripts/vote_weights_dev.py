"""Sensitivity of the BSD-Vote weights on DEVELOPMENT data only (no test numbers): development correct answers,
summed over the six development readers, for every setting of the 48-point grid used in scripts/fullev_gated.py.
Usage: python -m scripts.vote_weights_dev > runs/vote_weights_dev.txt"""
from scripts import gate_explore as G
from scripts.fullev_gated import ROOTS, rows
from scripts.hybrid_explore import GRID, hybrid
from specpath.metrics import em

READERS = ["Qwen2.5-7B", "Mistral-7B", "Falcon3-7B", "OLMo-3-7B", "Granite-4.2-8B", "Qwen2.5-14B"]


def main():
    data = [rows(ROOTS[r], n) for r in READERS for n in G.DEV]
    score = {w: sum(em(hybrid(*o["_fullev"][i], o["_self"][i][2], *w), o[""][i][0]["gold"])
                    for ids, o in data for i in ids) for w in GRID}
    top = sorted(GRID, key=lambda w: -score[w])
    print("weights (reader, samples, MC-CoT, drafts): development correct, six readers")
    for w in top[:10]:
        print(f"   {w}: {score[w]:.0f}")
    print(f"   worst: {top[-1]}: {score[top[-1]]:.0f}; settings within 10 of the best: "
          f"{sum(score[w] >= score[top[0]] - 10 for w in GRID)}/{len(GRID)}")


if __name__ == "__main__":
    main()
