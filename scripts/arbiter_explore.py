"""Exploration: learned candidate arbiter over {7B reader answer} U {distilled-3B draft answers}.
Leave-one-dataset-out (train on two datasets, test on the third) - for headroom only, final arbiter
must be trained on the distillation pool / dev split."""
import json
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression

from specpath.metrics import em, normalize

AB = {"unknown", "none", "not provided", "not mentioned", "n/a", "no information", ""}


def is_ab(p):
    return normalize(p) in AB or "not " in p.lower()[:12]


def L(p):
    return {json.loads(l)["id"]: json.loads(l) for l in open(p, encoding="utf-8")}


def cands(r, drafts):
    """Candidates keyed by normalized answer -> feature vector."""
    C = defaultdict(lambda: {"surface": None, "reader": 0, "n": 0, "py": []})
    nr = normalize(r)
    C[nr]["surface"] = r; C[nr]["reader"] = 1
    for d in drafts:
        k = normalize(d["answer"])
        if C[k]["surface"] is None:
            C[k]["surface"] = d["answer"]
        C[k]["n"] += 1; C[k]["py"].append(d["p_yes"])
    out = []
    rab = float(is_ab(r))
    for k, v in C.items():
        py = v["py"] or [0.0]
        f = [v["reader"], v["n"] / 4, max(py), float(np.mean(py)), sum(py) / 4, rab, float(is_ab(v["surface"])),
             v["reader"] * rab, v["reader"] * v["n"] / 4, len(C) / 5]
        out.append((v["surface"], f))
    return out


def build(name):
    rd = L(f"runs/results/{name}/chainrag.jsonl")
    dr = L(f"runs/results_distilled/{name}/specpath_nofallback.jsonl")
    Q = []
    for i in sorted(set(rd) & set(dr)):
        g = rd[i]["gold"]
        cs = cands(rd[i]["pred"], dr[i]["drafts"])
        Q.append((g, rd[i]["pred"], cs))
    return Q


names = ["2wiki_1000", "musique_1000", "hotpotqa_1000"]
data = {n: build(n) for n in names}
for test in names:
    X, y = [], []
    for n in names:
        if n == test:
            continue
        for g, r, cs in data[n]:
            for s, f in cs:
                X.append(f); y.append(em(s, g))
    clf = LogisticRegression(C=1.0, max_iter=2000).fit(np.array(X), np.array(y))
    tot = base = 0
    for g, r, cs in data[test]:
        sc = clf.decision_function(np.array([f for _, f in cs]))
        pick = cs[int(np.argmax(sc))][0]
        tot += em(pick, g); base += em(r, g)
    n = len(data[test])
    print(f"{test}: reader {100*base/n:.1f} -> learned arbiter {100*tot/n:.1f}")
