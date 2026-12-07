"""Offline test of an abstention-triggered cascade: keep the 7B single read; only where it abstains,
answer with the best distilled-drafter draft (by verifier P(Yes)). Uses logged results, no GPU.
Example: python -m scripts.abstain_cascade 2wiki_1000 musique_1000 hotpotqa_1000"""
import json
import random
import sys

from specpath.metrics import em, f1, normalize

AB = {"unknown", "none", "not provided", "not mentioned", "n/a", "no information", ""}


def is_ab(p):
    return normalize(p) in AB or "not " in p.lower()[:12]


def main():
    rng = random.Random(0)
    for name in sys.argv[1:]:
        base = {json.loads(l)["id"]: json.loads(l) for l in open(f"runs/results/{name}/chainrag.jsonl", encoding="utf-8")}
        dr = {json.loads(l)["id"]: json.loads(l) for l in open(f"runs/results_distilled/{name}/specpath_nofallback.jsonl", encoding="utf-8")}
        ids = sorted(set(base) & set(dr))
        e0 = e1 = f0 = f1s = 0
        diff = []
        n_ab = 0
        for i in ids:
            b, d = base[i], dr[i]
            pred = b["pred"]
            if is_ab(pred):
                n_ab += 1
                ok = [x for x in d["drafts"] if not is_ab(x["answer"])]
                if ok:
                    pred = max(ok, key=lambda x: x["p_yes"])["answer"]
            a0, a1 = em(b["pred"], b["gold"]), em(pred, b["gold"])
            e0 += a0; e1 += a1; f0 += f1(b["pred"], b["gold"]); f1s += f1(pred, b["gold"])
            diff.append(a1 - a0)
        n = len(ids)
        worse = sum(sum(diff[rng.randrange(n)] for _ in range(n)) <= 0 for _ in range(2000))
        print(f"{name}: single read EM {100 * e0 / n:.1f} F1 {100 * f0 / n:.1f} | cascade EM {100 * e1 / n:.1f} F1 {100 * f1s / n:.1f}"
              f" | drafts used on {100 * n_ab / n:.1f}% | p={worse / 2000:.3f}")


if __name__ == "__main__":
    main()
