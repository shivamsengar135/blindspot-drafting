"""Diagnostics for a results dir: retrieval recall, draft oracle, score calibration, failure samples.
Example: python -m scripts.analyze --index runs/index/2wiki_100"""
import argparse
import json
import statistics as st

import numpy as np

from specpath import retrieve as R
from specpath.index import Embedder, load_index
from specpath.metrics import acc, em, normalize


def load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return [json.loads(l) for l in f]
    except FileNotFoundError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--retrieval", action="store_true", help="recompute retrieval recall (needs GPU embedder)")
    a = ap.parse_args()
    res_dir = a.index.replace("index", "results")
    meta = json.load(open(f"{a.index}/meta.json"))
    print("index:", {k: meta[k] for k in ("passages", "triples", "nodes", "edges", "openie_s")})
    questions, corpus, G = load_index(a.index)
    n_syn = sum(1 for e in G["edges"] if e[4] == "syn")
    deg = [len(x) for x in G["adj"]]
    print(f"syn edges {n_syn}, mean degree {np.mean(deg):.1f}, isolated nodes {sum(d == 0 for d in deg)}")

    if a.retrieval:
        emb = Embedder()
        qe = emb([q["question"] for q in questions], query=True)
        hit_dense5 = hit_node = 0
        for q, e in zip(questions, qe):
            golds = [normalize(g) for g in q["answers"]]
            top = R.dense_passages(e, G, 5)
            hit_dense5 += any(g in normalize(corpus[p]["text"]) for p in top for g in golds)
            hit_node += any(g in G["name2id"] for g in golds)
        n = len(questions)
        print(f"gold in dense top-5 passages: {100 * hit_dense5 / n:.0f}% | gold is a graph node: {100 * hit_node / n:.0f}%")

    for m in ("specpath", "specrag_text"):
        rows = load(f"{res_dir}/{m}.jsonl")
        if not rows:
            continue
        print(f"\n== {m} ==")
        oracle = sum(any(em(d["answer"], r["gold"]) for d in r["drafts"]) for r in rows)
        best = sum(em(max(r["drafts"], key=lambda d: d["score"])["answer"], r["gold"]) if r["drafts"] else 0 for r in rows)
        print(f"oracle(any draft EM) {oracle}%  best-scored draft EM {best}%  final EM {sum(r['em'] for r in rows):.0f}%")
        good = [d for r in rows for d in r["drafts"] if em(d["answer"], r["gold"])]
        bad = [d for r in rows for d in r["drafts"] if not em(d["answer"], r["gold"])]
        for k in ("p_yes", "conf", "struct"):
            if good and k in good[0]:
                print(f"  {k:6s} correct drafts mean {st.mean(d[k] for d in good):.3f} | wrong {st.mean(d[k] for d in bad):.3f}")
        empty = sum(1 for r in rows for d in r["drafts"] if not d["answer"].strip())
        print(f"  drafts {sum(len(r['drafts']) for r in rows)}, empty answers {empty}")
        if "fallback" in rows[0]:
            fb = [r for r in rows if r["fallback"]]
            print(f"  fallback {len(fb)}: EM {sum(r['em'] for r in fb):.0f} / non-fallback EM {sum(r['em'] for r in rows if not r['fallback']):.0f} of {len(rows) - len(fb)}")
        print("  sample failures:")
        for r in [r for r in rows if not r["em"]][:6]:
            ds = "; ".join(f"{d['answer'][:30]!r} p={d['p_yes']:.2f}" + (f" s={d['struct']:.1f}" if "struct" in d else "") for d in r["drafts"])
            print(f"   Q: {r['question'][:80]} | gold {r['gold'][0]!r} | pred {r['pred'][:40]!r} | {ds}")

    for m in ("naive", "pathrag"):
        rows = load(f"{res_dir}/{m}.jsonl")
        if rows:
            print(f"\n{m} EM {sum(r['em'] for r in rows):.0f}, Acc {sum(r['acc'] for r in rows):.0f}; sample preds:",
                  [(r["pred"][:25], r["gold"][0][:25]) for r in rows[:5]])


if __name__ == "__main__":
    main()
