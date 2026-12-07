"""Learned candidate selector (logistic regression over logged signals), trained on DEV, evaluated once on TEST.
Per candidate: source flags, draft support, mean/max draft conf / P(Yes) / struct for that answer, MC letter probs,
pointwise P(Yes), MC-CoT choice; per question: reader abstained, #candidates.
Model selection on dev by leave-one-dataset-out; final model fit on all dev.
Usage: python -m scripts.learned_select _comp"""
import json
import os
import random
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

from specpath.metrics import em, normalize
from scripts.gate_explore import a2d, boot, is_ab, load

DEV = ["2wiki_300_o1000", "musique_300_o1000", "hotpotqa_300_o1000"]
TEST = ["2wiki_1000", "musique_1000", "hotpotqa_1000"]


USE_VP = os.environ.get("USE_VP", "1") == "1"


def feats(c, f, drafts, vp=None):
    """Returns list of (answer, feature vector, label) for the question's candidates."""
    rows = []
    vmax = max(vp.values()) if vp else 0.0
    rab = float(is_ab(c["reader"]))
    nc = len(c["cands"])
    for x in c["cands"]:
        ds = [d for d in drafts if normalize(d["answer"]) == x["key"]]
        g = lambda k, fn: fn([d[k] for d in ds]) if ds else 0.0
        v = [float("reader" in x["src"]), float("force" in x["src"]), x["src"].count("draft") / 4.0,
             g("conf", np.mean), g("conf", max), g("p_yes", np.mean), g("p_yes", max), g("struct", max),
             x.get("mc_lp", 0.0), x.get("mc_fwd", 0.0), x.get("pw", 0.0), x.get("mc_cot", 0.0),
             rab, nc / 6.0, float("reader" in x["src"]) * (1 - rab)]
        if USE_VP:
            p = (vp or {}).get(x["key"], 0.5)
            v += [p, float(p == vmax), p * float("reader" in x["src"])]
        rows.append((x["answer"], v, em(x["answer"], c["gold"])))
    return rows


def dataset(names, tag):
    Q = []
    for n in names:
        vf = f"{os.environ.get('RES', 'runs/results')}/{n}/verif{tag}.jsonl"
        V = {}
        if USE_VP:
            V = {json.loads(l)["id"]: json.loads(l)["vp"] for l in open(vf, encoding="utf-8")}
        for c, f, d in load(n, tag):
            Q.append((c, f, d, feats(c, f, d, V.get(c["id"]))))
    return Q


def fit(Q, C):
    X = [v for *_, fs in Q for _, v, _ in fs]
    y = [l for *_, fs in Q for _, _, l in fs]
    return LogisticRegression(C=C, max_iter=2000).fit(np.array(X), np.array(y))


def predict(m, Q):
    out = []
    for c, f, d, fs in Q:
        if not fs:
            out.append(em(a2d(c, f, d), c["gold"]))
            continue
        s = m.predict_proba(np.array([v for _, v, _ in fs]))[:, 1]
        out.append(fs[int(np.argmax(s))][2])
    return out


tag = sys.argv[1] if len(sys.argv) > 1 else "_comp"
SEL = [n for n in ("2wiki_600_o1700", "musique_600_o1700", "hotpotqa_600_o1700")
       if os.path.exists(f"runs/results/{n}/choose{tag}.jsonl")] if not USE_VP else []  # verifier was trained on SEL
# selection split trains the LR; dev is the held-out model-selection set. Without SEL: leave-one-dev-dataset-out.
D = {n: dataset([n], tag) for n in DEV}
S = [q for n in SEL for q in dataset([n], tag)]
print(f"[{tag or 'std'}] vp={USE_VP} train on {'SEL+' if S else ''}dev; model selection:")
best = None
for C in (0.01, 0.1, 1.0, 10.0):
    tot, tot_a = 0, 0
    for held in DEV:
        m = fit(S + [q for n in DEV if n != held for q in D[n]], C)
        tot += sum(predict(m, D[held]))
        tot_a += sum(em(a2d(c, f, d), c["gold"]) for c, f, d, _ in D[held])
    print(f"   C={C}: learned {tot} vs Abstain2Draft {tot_a} (of 900)")
    if best is None or tot > best[1]:
        best = (C, tot)
m = fit(S + [q for n in DEV for q in D[n]], best[0])
print("TEST (fit on all dev, C=%s):" % best[0])
for n in TEST:
    Q = dataset([n], tag)
    r = predict(m, Q)
    a = [em(a2d(c, f, d), c["gold"]) for c, f, d, _ in Q]
    rd = [em(c["reader"], c["gold"]) for c, *_ in Q]
    print(f"   {n}: reader {100*np.mean(rd):.1f} | Abstain2Draft {100*np.mean(a):.1f} | learned {100*np.mean(r):.1f} "
          f"| p(>A2D)={boot([x - y for x, y in zip(r, a)]):.3f}")
