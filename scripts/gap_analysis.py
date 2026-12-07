"""Plan-B diagnostic: where does the single 7B read (code key chainrag) fail although the gold answer
is in its evidence? Buckets: right (EM), surface mismatch (gold contained / F1>=0.5), wrong answer.
Example: python -m scripts.gap_analysis runs/results/2wiki_1000 runs/results/musique_1000"""
import json
import sys
from collections import Counter, defaultdict


def main():
    for d in sys.argv[1:]:
        ret = {json.loads(l)["id"]: json.loads(l) for l in open(f"{d}/retrieval.jsonl", encoding="utf-8")}
        rows = [json.loads(l) for l in open(f"{d}/chainrag.jsonl", encoding="utf-8")]
        tot = Counter()
        by_type = defaultdict(Counter)
        for r in rows:
            rt = ret[r["id"]]
            hit = rt["chain_evidence"]
            if r["em"]:
                b = "EM"
            elif r["acc"] or r["f1"] >= 0.5:
                b = "surface"
            else:
                b = "wrong"
            key = ("in-evidence" if hit else "missing") + ":" + b
            tot[key] += 1
            by_type[rt.get("type")][key] += 1
        n = len(rows)
        print(f"== {d} (n={n})")
        for k in sorted(tot):
            print(f"  {k:22s} {100 * tot[k] / n:5.1f}%")
        for t, c in sorted(by_type.items(), key=lambda x: -sum(x[1].values())):
            m = sum(c.values())
            inev = sum(v for k, v in c.items() if k.startswith("in-evidence"))
            print(f"  type {str(t):16s} n={m:4d} in-evidence {100 * inev / m:5.1f}%  "
                  f"EM|in-ev {100 * c['in-evidence:EM'] / max(inev, 1):5.1f}%  wrong|in-ev {100 * c['in-evidence:wrong'] / max(inev, 1):5.1f}%")


if __name__ == "__main__":
    main()
