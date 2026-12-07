"""Trained answer verifier (3B, Yes/No) for candidate selection.
  data : pointwise examples {system, prompt, target} from candidate sets on FRESH splits (disjoint from test/dev and
         from every drafter's training pool); labels from gold EM. Train with scripts.train_drafter.
  score: P(Yes) of the trained verifier for every candidate in choose{tag}.jsonl -> verif{tag}.jsonl
Examples:
  python -m scripts.verifier data --names 2wiki_600_o1700 musique_600_o1700 hotpotqa_600_o1700 --out runs/verifier/train.jsonl
  python -m scripts.verifier score --names 2wiki_1000 --model runs/verifier3b --tags "" _comp"""
import argparse
import json
import os
import random

from specpath.metrics import em

RES = os.environ.get("RES", "runs/results")
PROMPT = """Evidence:
{evidence}

Question: {q}
Candidate answer: {a}

Considering the evidence (follow the chain of relations hop by hop) and your own knowledge, is the candidate the correct answer to the question? Answer Yes or No."""


def pipeline(name, V):
    from types import SimpleNamespace

    from specpath.index import Embedder, load_index
    from specpath.methods import Pipeline
    questions, corpus, graph = load_index(f"runs/index/{name}")
    cfg = SimpleNamespace(num_drafts=4, top_paths=12, max_hops=3, dense_k=10, text_clusters=3, dense_seeds=2, hop_cost=0.4)
    P = Pipeline(questions, corpus, graph, Embedder(), V, V, cfg)
    P.prepare()
    return questions, P


def cands(name, tags):
    """id -> {key: candidate} (union over tags) plus gold."""
    out = {}
    for t in tags:
        p = f"{RES}/{name}/choose{t}.jsonl"
        if not os.path.exists(p):
            continue
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            d = out.setdefault(r["id"], {"gold": r["gold"], "c": {}})
            for c in r["cands"]:
                d["c"].setdefault(c["key"], c["answer"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["data", "score"])
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--tags", nargs="+", default=["", "_comp"])
    ap.add_argument("--out", default="runs/verifier/train.jsonl")
    ap.add_argument("--model", default="runs/verifier3b")
    ap.add_argument("--neg-ratio", type=float, default=2.0, help="max negatives per positive (data mode)")
    a = ap.parse_args()
    from specpath.llm import LLM
    from specpath.methods import SYSTEM
    if a.mode == "data":
        V = LLM("Qwen/Qwen2.5-7B-Instruct", 0.80, "fp8", kv_gb=8.0)
        pos, neg = [], []
        for name in a.names:
            questions, P = pipeline(name, V)
            C = cands(name, a.tags)
            for i, q in enumerate(questions):
                if q["id"] not in C:
                    continue
                ev = P.full_evidence(i)
                for k, ans in C[q["id"]]["c"].items():
                    y = em(ans, C[q["id"]]["gold"])
                    (pos if y else neg).append({"qid": q["id"], "system": SYSTEM, "prompt": PROMPT.format(evidence=ev, q=q["question"], a=ans),
                                                "target": "Yes" if y else "No"})
        rng = random.Random(0)
        rng.shuffle(neg)
        rows = pos + neg[: int(a.neg_ratio * len(pos))]
        rng.shuffle(rows)
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(f"positives {len(pos)}, negatives {len(neg)} -> wrote {len(rows)} to {a.out}", flush=True)
    else:
        V = LLM("Qwen/Qwen2.5-7B-Instruct", 0.55, "fp8", kv_gb=2.5)
        S = LLM(a.model, 0.30, "fp8", max_model_len=6144, kv_gb=1.5)
        for name in a.names:
            questions, P = pipeline(name, V)
            for t in a.tags:
                p = f"{RES}/{name}/choose{t}.jsonl"
                if not os.path.exists(p):
                    continue
                R = [json.loads(l) for l in open(p, encoding="utf-8")]
                qi = {q["id"]: i for i, q in enumerate(questions)}
                jobs = [(r["id"], c["key"], PROMPT.format(evidence=P.full_evidence(qi[r["id"]]), q=questions[qi[r["id"]]]["question"], a=c["answer"]))
                        for r in R for c in r["cands"]]
                outs = S.yes_prob([j[2] for j in jobs], system=SYSTEM)
                res = {}
                for (rid, k, _), g in zip(jobs, outs):
                    res.setdefault(rid, {})[k] = g.p_yes
                with open(f"{RES}/{name}/verif{t}.jsonl", "w", encoding="utf-8") as f:
                    f.writelines(json.dumps({"id": rid, "vp": v}) + "\n" for rid, v in res.items())
                print(f"{name}{t}: scored {len(jobs)} candidates", flush=True)


if __name__ == "__main__":
    main()
