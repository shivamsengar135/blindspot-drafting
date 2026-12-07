"""Plan-B prototype on dev: graph-candidate verification (GCV).
The 7B reader often abstains or answers the wrong hop although the gold answer is in its evidence.
GCV enumerates answer candidates from the OpenIE graph restricted to the evidence passages (+ yes/no and
the reader's own answer), and the same 7B scores every candidate with P(Yes) against the evidence.
The evidence comes first in the prompt, so all candidates share one prefix-cached prefill.
Example: python -m scripts.plan_b_dev --index runs/index/2wiki_300_o1000 --n 300"""
import argparse
import json
import os
from types import SimpleNamespace

from specpath.metrics import em, f1, normalize

CAND_PROMPT = """Evidence:
{evidence}

Question: {q}
Proposed answer: {a}

Using the evidence (and your own knowledge only where the evidence is silent), is the proposed answer the correct answer to the question, in the form the question asks for? Answer Yes or No."""

ABSTAIN = {"unknown", "none", "not provided", "not mentioned", "n/a", "no information", ""}


def candidates(P, qi, pids):
    G, ev = P.G, set(pids)
    names = []
    for a, b, r, pid, kind in G["edges"]:
        if kind == "fact" and pid in ev:
            names += [G["names"][a], G["names"][b]]
    names += [P.C[p]["title"] for p in pids] + ["yes", "no"]
    seen, out = set(), []
    for n in names:
        k = normalize(n)
        if k and k not in seen and len(n) <= 80:
            seen.add(k)
            out.append(n)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--max-cands", type=int, default=120)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from specpath import retrieve as R
    from specpath.index import Embedder, load_index
    from specpath.llm import LLM
    from specpath.methods import Pipeline

    questions, corpus, graph = load_index(a.index)
    questions = questions[: a.n]
    V = LLM("Qwen/Qwen2.5-7B-Instruct", 0.80, "fp8", kv_gb=8.0)
    emb = Embedder()
    cfg = SimpleNamespace(num_drafts=4, top_paths=12, max_hops=3, dense_k=10, text_clusters=3, dense_seeds=2, hop_cost=0.4)
    P = Pipeline(questions, corpus, graph, emb, V, V, cfg)
    P.prepare()
    reader = P.chainrag()
    items, per_q = [], []
    for qi, q in enumerate(questions):
        pids = list(dict.fromkeys(R.path_passages(P.paths_chain[qi], graph)[:6] + list(P.dense[qi][:3])))
        cands = candidates(P, qi, pids)[: a.max_cands]
        rp = reader[qi]["pred"]
        if normalize(rp) not in ABSTAIN and normalize(rp) not in {normalize(c) for c in cands}:
            cands.append(rp)
        ev = P.full_evidence(qi)
        per_q.append((len(items), len(cands), cands))
        items += [CAND_PROMPT.format(evidence=ev, q=q["question"], a=c) for c in cands]
    ver = V.yes_prob(items)
    res = {"reader": [], "gcv": [], "gcv_hybrid": []}
    stats = {"cand_recall": 0, "reader_abstain": 0, "n_cands": 0}
    rows = []
    for qi, (q, (s, k, cands)) in enumerate(zip(questions, per_q)):
        golds = q["answers"]
        py = [v.p_yes for v in ver[s:s + k]]
        best = max(range(k), key=lambda i: py[i]) if k else None
        rp = reader[qi]["pred"]
        gcv = cands[best] if best is not None else rp
        abst = normalize(rp) in ABSTAIN
        # hybrid: keep the reader's answer unless it abstained or a candidate is clearly preferred
        rp_score = next((py[i] for i, c in enumerate(cands) if normalize(c) == normalize(rp)), 0.0)
        hyb = gcv if (abst or (best is not None and py[best] > rp_score + 0.2)) else rp
        stats["cand_recall"] += any(em(c, golds) or normalize(g) == normalize(c) for c in cands for g in golds)
        stats["reader_abstain"] += abst
        stats["n_cands"] += k
        for m, p in (("reader", rp), ("gcv", gcv), ("gcv_hybrid", hyb)):
            res[m].append((em(p, golds), f1(p, golds)))
        rows.append({"id": q["id"], "question": q["question"], "gold": golds, "reader": rp, "gcv": gcv, "hybrid": hyb,
                     "top": sorted(zip(py, cands), reverse=True)[:5]})
    n = len(questions)
    out = a.out or a.index.replace("index", "planb")
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/gcv.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False, default=float) + "\n" for r in rows)
    summ = {m: {"EM": 100 * sum(e for e, _ in v) / n, "F1": 100 * sum(x for _, x in v) / n} for m, v in res.items()}
    summ["stats"] = {"cand_recall": 100 * stats["cand_recall"] / n, "reader_abstain": 100 * stats["reader_abstain"] / n,
                     "mean_cands": stats["n_cands"] / n, "verifier_prompts": len(items)}
    json.dump(summ, open(f"{out}/summary.json", "w"), indent=2)
    print(a.index, json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
