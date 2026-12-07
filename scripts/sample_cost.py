"""Per-question cost of the reader's own samples (SC-5 = 4 samples, SC-17 = 16 samples), from self_samples summaries.
Usage: python -m scripts.sample_cost <root e.g. runs>"""
import json
import os
import sys

root = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "runs"
for tag in ("_self", "_self16"):
    for n in ("2wiki_1000", "musique_1000", "hotpotqa_1000"):
        p = f"{root}/results{tag}/{n}/summary.json"
        if os.path.exists(p):
            s = json.load(open(p))
            print(f"{tag:8s} {n:14s} n={s['n']:2d} s/q {s['sec_per_q']:.2f} gen tok/q {s['gen_tokens_per_q']:.0f} prompt tok/q {s['prompt_tokens_per_q']:.0f}")
