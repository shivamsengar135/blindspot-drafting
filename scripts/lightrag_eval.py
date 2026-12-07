"""EM / F1 / Acc of the LightRAG baseline predictions, plus paired bootstrap p of BSD (Qwen2.5-7B, standard drafter,
frozen rule) over LightRAG on EM, F1 and Acc. Usage: python -m scripts.lightrag_eval"""
import json
import os

from scripts import gate_explore as G
from specpath.metrics import acc, em, f1

G.RES = "runs/results"
for ds in G.TEST:
    p = f"runs/lightrag_{ds}_pred.jsonl"
    if not os.path.exists(p):
        print(f"{ds}: missing {p}")
        continue
    L = {json.loads(l)["id"]: json.loads(l) for l in open(p, encoding="utf-8")}
    rows = [x for x in G.load(ds, "") if x[0]["id"] in L]
    out = {}
    for name, fn in (("EM", em), ("F1", f1), ("Acc", acc)):
        lr = [fn(L[c["id"]]["answer"], c["gold"]) for c, _, _ in rows]
        b = [fn(G.rule(c, f, d, *G.FIXED_RULE), c["gold"]) for c, f, d in rows]
        out[name] = (100 * sum(lr) / len(lr), 100 * sum(b) / len(b), G.boot([x - y for x, y in zip(b, lr)]))
    errs = sum(L[c["id"]]["answer"].startswith("ERROR") for c, _, _ in rows)
    print(f"{ds} (n={len(rows)}, errors {errs}): " + " | ".join(
        f"{k} LightRAG {v[0]:.1f} BSD {v[1]:.1f} p={v[2]:.3f}" for k, v in out.items()))
