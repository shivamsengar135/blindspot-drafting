"""Paired bootstrap significance of EM differences between two methods on each results dir.
Example: python -m scripts.significance chainrag pathrag runs/results/2wiki_1000 runs/results/musique_1000"""
import json
import random
import sys

from specpath.metrics import em


def load(d, m):
    return {(r := json.loads(l))["id"]: em(r["pred"], r["gold"]) for l in open(f"{d}/{m}.jsonl", encoding="utf-8")}


def main():
    a, b, dirs = sys.argv[1], sys.argv[2], sys.argv[3:]
    rng = random.Random(0)
    for d in dirs:
        A, B = load(d, a), load(d, b)
        ids = sorted(set(A) & set(B))
        diff = [A[i] - B[i] for i in ids]
        obs = 100 * sum(diff) / len(diff)
        n, worse = len(diff), 0
        for _ in range(10000):
            s = sum(diff[rng.randrange(n)] for _ in range(n))
            worse += s <= 0
        print(f"{d}: {a} - {b} = {obs:+.1f} EM (n={n}), bootstrap p = {worse / 10000:.4f}")


if __name__ == "__main__":
    main()
