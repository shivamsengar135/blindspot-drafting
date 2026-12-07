"""How good is the trained 3B verifier on its own? AUC of P(Yes) vs gold, and argmax-vp selection EM.
Usage: python -m scripts.verif_eval _comp"""
import json
import os
import sys

from sklearn.metrics import roc_auc_score

from specpath.metrics import em
from scripts.gate_explore import a2d, load

RES = os.environ.get("RES", "runs/results")
tag = sys.argv[1] if len(sys.argv) > 1 else "_comp"
for n in ["2wiki_300_o1000", "musique_300_o1000", "hotpotqa_300_o1000", "2wiki_1000", "musique_1000", "hotpotqa_1000"]:
    V = {json.loads(l)["id"]: json.loads(l)["vp"] for l in open(f"{RES}/{n}/verif{tag}.jsonl", encoding="utf-8")}
    y, s, arg, rd, a, reader_ok_vp = [], [], [], [], [], []
    for c, f, d in load(n, tag):
        vp = V.get(c["id"], {})
        for x in c["cands"]:
            if x["key"] in vp:
                y.append(em(x["answer"], c["gold"])); s.append(vp[x["key"]])
        best = max(c["cands"], key=lambda x: vp.get(x["key"], 0)) if c["cands"] else None
        arg.append(em(best["answer"], c["gold"]) if best else em(a2d(c, f, d), c["gold"]))
        rd.append(em(c["reader"], c["gold"])); a.append(em(a2d(c, f, d), c["gold"]))
    N = len(rd)
    print(f"{n}{tag}: AUC {roc_auc_score(y, s):.3f} | pos rate {sum(y)/len(y):.2f} | reader {100*sum(rd)/N:.1f} "
          f"A2D {100*sum(a)/N:.1f} vp-argmax {100*sum(arg)/N:.1f}")
