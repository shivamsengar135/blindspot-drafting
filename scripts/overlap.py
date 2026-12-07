"""Blind-spot overlap between each reader and the (fixed, Qwen-distilled) standard drafter, on the test sets.
For non-abstaining reader errors: rescue = some draft is correct; echo = some draft repeats the reader's wrong answer.
Usage: python -m scripts.overlap"""
import os

from scripts import gate_explore as G
from specpath.metrics import em, normalize

READERS = {
    "Granite-4.2-8B": "runs/rd_granite42_8b_long/results",  # 1024-token reader budget (job 65)
    "Mistral-7B": "runs/r2/results",
    "OLMo-3-7B": "runs/rd_olmo3_7b/results",
    "Falcon3-7B": "runs/rd_falcon3_7b/results",
    "Qwen2.5-7B": "runs/results",
    "Qwen2.5-14B": "runs/rd_qwen25_14b/results",
}

print(f"{'reader':16s} {'errors':>6s} {'rescue%':>8s} {'echo%':>7s} {'draft-agree-on-correct%':>24s}")
for name, res in READERS.items():
    G.RES = res  # load() then reads this reader's own drafts from <dirname(res)>/results_distilled
    err = resc = echo = cor = agree_c = 0
    for ds in G.TEST:
        if not os.path.exists(f"{res}/{ds}/choose.jsonl"):
            continue
        for c, _, drafts in G.load(ds, ""):
            r = c["reader"]
            if G.is_ab(r):
                continue
            ans = [d["answer"] for d in drafts]
            same = any(normalize(a) == normalize(r) for a in ans)
            if em(r, c["gold"]):
                cor += 1
                agree_c += same
            else:
                err += 1
                resc += any(em(a, c["gold"]) for a in ans)
                echo += same
    print(f"{name:16s} {err:6d} {100 * resc / err:8.1f} {100 * echo / err:7.1f} {100 * agree_c / max(cor, 1):24.1f}")
