"""Complementary (error-targeted) distillation data: same teacher rationales and the same 6000-example budget as
the standard drafter, but examples from distillation-pool questions where the 7B single read FAILS (wrong or
abstained) are taken first; the rest of the budget is filled with reader-correct questions.
Example: python -m scripts.make_complementary --out runs/distill_comp/all.jsonl"""
import argparse
import json
import os
import random

from specpath.metrics import em


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/distill_comp/all.jsonl")
    ap.add_argument("--budget", type=int, default=6000)
    ap.add_argument("--fail-share", type=float, default=1.0, help="max share of the budget from reader-failure questions")
    a = ap.parse_args()
    rng = random.Random(0)
    fail, ok = [], []
    for ds in ("2wiki", "musique", "hotpotqa"):
        res = os.environ.get("RES", "runs/results")
        rd = {json.loads(l)["id"]: json.loads(l) for l in open(f"{res}/{ds}_400_o1300/chainrag.jsonl", encoding="utf-8")}
        for l in open(f"runs/distill/{ds}.jsonl", encoding="utf-8"):
            r = json.loads(l)
            q = rd.get(r["qid"])
            if q is None:
                continue
            (ok if em(q["pred"], q["gold"]) else fail).append(l)
    rng.shuffle(fail); rng.shuffle(ok)
    nf = min(len(fail), int(a.budget * a.fail_share))
    rows = fail[:nf] + ok[: a.budget - nf]
    rng.shuffle(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w", encoding="utf-8").writelines(rows)
    print(f"reader-failure examples {len(fail)}, reader-correct {len(ok)} -> wrote {len(rows)} ({nf} failure)")


if __name__ == "__main__":
    main()
