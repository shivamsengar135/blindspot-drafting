"""Run methods on an indexed subset and report EM / F1 / Acc, tokens and wall time.
Example: python -m scripts.run_eval --index runs/index/2wiki_100"""
import argparse
import json
import os
import time
from types import SimpleNamespace

from specpath.metrics import acc, em, f1

ALL = ["naive", "pathrag", "chainrag", "specrag_text", "specpath", "specpath_nostruct", "specpath_novote",
       "specpath_nofallback", "specpath_randgroup"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--methods", default="naive,pathrag,specrag_text,specpath")
    ap.add_argument("--verifier", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--verifier-quant", default="fp8")
    ap.add_argument("--drafter", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--drafter-quant", default="fp8")
    # 20 GB card: 7B FP8 verifier (~9.5 GB weights) + 3B FP8 drafter (~3.4 GB) + KV caches + embedder
    ap.add_argument("--verifier-mem", type=float, default=0.55)
    ap.add_argument("--drafter-mem", type=float, default=0.30)
    ap.add_argument("--verifier-kv-gb", type=float, default=2.5)
    ap.add_argument("--drafter-kv-gb", type=float, default=1.5)
    ap.add_argument("--verify", default="rationale", choices=["rationale", "full"])
    ap.add_argument("--config", default=None, help="JSON of tuned weights (from scripts.tune) overriding defaults")
    ap.add_argument("--num-drafts", type=int, default=4)
    ap.add_argument("--top-paths", type=int, default=12)
    ap.add_argument("--max-hops", type=int, default=3)
    ap.add_argument("--dense-k", type=int, default=10)
    ap.add_argument("--text-clusters", type=int, default=3)
    ap.add_argument("--tau", type=float, default=-2.0, help="fallback if best draft log-score < tau")
    ap.add_argument("--w-conf", type=float, default=0.5)
    ap.add_argument("--w-pyes", type=float, default=1.0)
    ap.add_argument("--w-struct", type=float, default=1.0)
    ap.add_argument("--w-vote", type=float, default=1.0)
    ap.add_argument("--dense-seeds", type=int, default=2)
    ap.add_argument("--hop-cost", type=float, default=0.4)  # dev sweep: evidence recall 75.3%, node recall 33%
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.config:
        for k, v in json.load(open(a.config)).items():
            setattr(a, k, v)
    methods = a.methods.split(",") if a.methods != "all" else ALL
    out = a.out or a.index.replace("index", "results")
    os.makedirs(out, exist_ok=True)

    from specpath.index import Embedder, load_index
    from specpath.llm import LLM
    from specpath.methods import Pipeline

    questions, corpus, graph = load_index(a.index)
    # Start vLLM engines before anything else touches CUDA in this process.
    V = LLM(a.verifier, a.verifier_mem, None if a.verifier_quant == "none" else a.verifier_quant, kv_gb=a.verifier_kv_gb)
    D = LLM(a.drafter, a.drafter_mem, None if a.drafter_quant == "none" else a.drafter_quant, max_model_len=6144,
            kv_gb=a.drafter_kv_gb)
    emb = Embedder()
    cfg = SimpleNamespace(num_drafts=a.num_drafts, top_paths=a.top_paths, max_hops=a.max_hops, dense_k=a.dense_k,
                          text_clusters=a.text_clusters, tau=a.tau, w_conf=a.w_conf, w_vote=a.w_vote,
                          w_pyes=a.w_pyes, w_struct=a.w_struct, dense_seeds=a.dense_seeds, verify=a.verify,
                          hop_cost=a.hop_cost)
    P = Pipeline(questions, corpus, graph, emb, V, D, cfg)
    P.prepare()
    avg_paths = sum(len(p) for p in P.paths) / len(P.paths)
    print(f"retrieval ready in {P.timings['prepare_s']:.1f}s, avg paths/question {avg_paths:.1f}", flush=True)
    from specpath import retrieve as R
    from specpath.metrics import normalize
    rec = {}
    text = lambda ps: normalize(" ".join(corpus[p]["text"] for p in ps))
    with open(f"{out}/retrieval.jsonl", "w", encoding="utf-8") as f:
        for qi, q in enumerate(questions):
            golds = [normalize(g) for g in q["answers"] if normalize(g)]
            hit = {"dense5": any(g in text(P.dense[qi][:5]) for g in golds)}
            for tag, paths in (("flow", P.paths_flow[qi]), ("chain", P.paths_chain[qi])):
                nodes = {normalize(graph["names"][n]) for p in paths for n in p.nodes}
                pp = R.path_passages(paths, graph)[:6]
                hit[f"{tag}_nodes"] = any(g in nodes for g in golds)
                hit[f"{tag}_evidence"] = any(g in text(pp + P.dense[qi][:3]) for g in golds)
            hit["path_nodes"], hit["evidence"] = hit["chain_nodes"], hit["chain_evidence"]
            for k, v in hit.items():
                rec[k] = rec.get(k, 0) + v
            f.write(json.dumps({"id": q["id"], "type": q.get("type"), "seeds": [graph["names"][s] for s in P.seeds[qi]],
                                "paths": [R.path_text(p, graph, i + 1) for i, p in enumerate(P.paths[qi])],
                                **hit}, ensure_ascii=False) + "\n")
    print("answer recall %:", {k: round(100 * v / len(questions), 1) for k, v in rec.items()}, flush=True)

    summary = {}
    for m in methods:
        fn = {"specpath_nostruct": lambda: P.specpath(use_struct=False),
              "specpath_nofallback": lambda: P.specpath(use_fallback=False),
              "specpath_novote": lambda: P.specpath(use_vote=False),
              "specpath_randgroup": lambda: P.specpath(grouping="random")}.get(m) or getattr(P, m)
        v0, d0 = dict(V.stats), dict(D.stats)
        t = time.time()
        res = fn()
        dt = time.time() - t
        n = len(questions)
        rows = []
        for q, r in zip(questions, res):
            r.update(id=q["id"], question=q["question"], gold=q["answers"],
                     em=em(r["pred"], q["answers"]), f1=f1(r["pred"], q["answers"]), acc=acc(r["pred"], q["answers"]))
            rows.append(r)
        with open(f"{out}/{m}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False, default=float) + "\n" for r in rows)
        tok = lambda st, s0: (st["prompt_tokens"] + st["gen_tokens"] - s0["prompt_tokens"] - s0["gen_tokens"]) / n
        s = {"EM": 100 * sum(r["em"] for r in rows) / n, "F1": 100 * sum(r["f1"] for r in rows) / n,
             "Acc": 100 * sum(r["acc"] for r in rows) / n, "sec_per_q": dt / n,
             "verifier_tok_per_q": tok(V.stats, v0), "drafter_tok_per_q": tok(D.stats, d0)}
        if "drafts" in rows[0]:
            s["fallback_rate"] = 100 * sum(r.get("fallback", False) for r in rows) / n
        summary[m] = s
        print(m, {k: round(v, 2) for k, v in s.items()}, flush=True)

    json.dump({"args": vars(a), "prepare_s": P.timings["prepare_s"], "avg_paths": avg_paths, "results": summary},
              open(f"{out}/summary.json", "w"), indent=2)
    print(f"\n{'method':22s} {'EM':>6s} {'F1':>6s} {'Acc':>6s} {'s/q':>6s} {'V-tok/q':>8s} {'D-tok/q':>8s} {'FB%':>5s}")
    for m, s in summary.items():
        print(f"{m:22s} {s['EM']:6.1f} {s['F1']:6.1f} {s['Acc']:6.1f} {s['sec_per_q']:6.2f} "
              f"{s['verifier_tok_per_q']:8.0f} {s['drafter_tok_per_q']:8.0f} {s.get('fallback_rate', 0):5.1f}")


if __name__ == "__main__":
    main()
