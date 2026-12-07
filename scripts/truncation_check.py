"""Robustness check: does BSD's gain over A2D come from overriding truncated reader outputs?
A truncated output (the reader's reasoning ran past the 384-token budget, so the stored "answer" is raw text) is
treated by A2D as a real answer, which BSD may override. Here we recompute BSD - A2D (global rule) on the
questions whose reader output is NOT truncated, for every reader and drafter.
Usage: python -m scripts.truncation_check"""
import os

from scripts import gate_explore as G
from specpath.metrics import em

READERS = {"Granite-4.2-8B": "runs/rd_granite42_8b_long/results", "Granite-384tok": "runs/rd_granite42_8b/results",
           "Mistral-7B": "runs/r2/results",
           "OLMo-3-7B": "runs/rd_olmo3_7b/results", "Falcon3-7B": "runs/rd_falcon3_7b/results",
           "Qwen2.5-7B": "runs/results", "Qwen2.5-14B": "runs/rd_qwen25_14b/results"}


def truncated(p):
    return '"reasoning"' in p or len(p) > 200


for name, res in READERS.items():
    G.RES = res
    for tag in ("", "_xfam"):
        cells = []
        for ds in G.TEST:
            if not os.path.exists(f"{res}/{ds}/choose{tag}.jsonl"):
                continue
            rows = G.load(ds, tag)
            keep = [(c, f, d) for c, f, d in rows if not truncated(c["reader"])]
            a = [em(G.a2d(c, f, d), c["gold"]) for c, f, d in keep]
            b = [em(G.rule(c, f, d, *G.FIXED_RULE), c["gold"]) for c, f, d in keep]
            full_a = sum(em(G.a2d(c, f, d), c["gold"]) for c, f, d in rows)
            full_b = sum(em(G.rule(c, f, d, *G.FIXED_RULE), c["gold"]) for c, f, d in rows)
            cells.append(f"{ds.split('_')[0]}: trunc {len(rows) - len(keep)} | all {100 * (full_b - full_a) / len(rows):+.1f}"
                         f" | clean {100 * (sum(b) - sum(a)) / max(len(keep), 1):+.1f} p={G.boot([x - y for x, y in zip(b, a)]):.3f}")
        if cells:
            print(f"{name:15s} {tag or '_std':6s} " + " || ".join(cells))
