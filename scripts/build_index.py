"""Build the graph index for a benchmark subset.
Example: python -m scripts.build_index --dataset 2wiki --n 100"""
import argparse
import json
import time

from specpath import data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(data.LOADERS) + list(data.STD_NAMES))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--llm", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--quant", default="fp8", help="fp8 uses Ada FP8 tensor cores; 'none' for bf16")
    ap.add_argument("--gpu-mem", type=float, default=0.75)
    ap.add_argument("--offset", type=int, default=0, help="1000 = disjoint dev/tuning set")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or f"runs/index/{a.dataset}_{a.n}" + (f"_o{a.offset}" if a.offset else "")

    from specpath.index import Embedder, build_graph, openie, save
    from specpath.llm import LLM

    questions, corpus = data.load(a.dataset, a.n, offset=a.offset)
    print(f"{len(questions)} questions, {len(corpus)} passages", flush=True)

    t0 = time.time()
    llm = LLM(a.llm, a.gpu_mem, None if a.quant == "none" else a.quant)  # start vLLM before CUDA is touched
    emb = Embedder()
    triples = openie(llm, corpus)
    t1 = time.time()
    graph = build_graph(triples, corpus, emb)
    t2 = time.time()
    save(out, questions, corpus, triples, graph)
    meta = {"dataset": a.dataset, "n": a.n, "passages": len(corpus), "triples": len(triples),
            "nodes": len(graph["names"]), "edges": len(graph["edges"]),
            "openie_s": round(t1 - t0, 1), "graph_s": round(t2 - t1, 1), "llm_stats": llm.stats}
    json.dump(meta, open(f"{out}/meta.json", "w"), indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
