"""Control for "SC-5 + BSD is just ensembling": the SAME 3B drafter (cross-family, runs/drafter_xfam) writes the same
number of drafts (4), but every draft reads the reader's FULL evidence; diversity comes from sampling
(temperature 0.7, top-p 0.95) instead of from different evidence subsets. Retrieval is prepared with the reader,
exactly as in the BSD runs (run_reader_xfam.sh), so evidence is identical.
Writes <dirname(RES)>/results_fullev/<name>/specpath_nofallback.jsonl (drafts format) and summary.json.
Usage: RES=<root>/results READER=<hf> READER_QUANT=fp8 python -m scripts.fullev_drafts --name 2wiki_1000 [--vm 0.55 --dm 0.30]"""
import argparse
import json
import os
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--vm", type=float, default=0.55)
    ap.add_argument("--dm", type=float, default=0.30)
    ap.add_argument("--kv", type=float, default=2.5)
    ap.add_argument("--drafter", default="runs/drafter_xfam")
    a = ap.parse_args()
    from types import SimpleNamespace

    from specpath.index import Embedder, load_index
    from specpath.llm import LLM, _convs, parse_json
    from specpath.methods import DRAFT_PROMPT, DRAFT_SCHEMA, SYSTEM, Pipeline
    from vllm import SamplingParams

    RES = os.environ.get("RES", "runs/results")
    out_dir = os.path.join(os.path.dirname(RES.rstrip("/")), "results_fullev", a.name)
    questions, corpus, graph = load_index(f"runs/index/{a.name}")
    rq = os.environ.get("READER_QUANT", "fp8")
    V = LLM(os.environ.get("READER", "Qwen/Qwen2.5-7B-Instruct"), a.vm, None if rq == "none" else rq, kv_gb=a.kv)
    D = LLM(a.drafter, a.dm, "fp8", max_model_len=6144, kv_gb=1.5)
    emb = Embedder()
    cfg = SimpleNamespace(num_drafts=4, top_paths=12, max_hops=3, dense_k=10, text_clusters=3, dense_seeds=2, hop_cost=0.4)
    P = Pipeline(questions, corpus, graph, emb, V, D, cfg)
    P.prepare()
    prompts = [DRAFT_PROMPT.format(evidence=P.full_evidence(i, "chain"), q=q["question"]) for i, q in enumerate(questions)]
    try:
        from vllm.sampling_params import StructuredOutputsParams
        so = {"structured_outputs": StructuredOutputsParams(json=DRAFT_SCHEMA)}
    except ImportError:
        from vllm.sampling_params import GuidedDecodingParams
        so = {"guided_decoding": GuidedDecodingParams(json=DRAFT_SCHEMA)}
    sp = SamplingParams(n=a.n, temperature=0.7, top_p=0.95, max_tokens=320, seed=0, **so)
    t0 = time.time()
    outs = D.llm.chat(_convs(prompts, SYSTEM), sampling_params=sp, use_tqdm=True,
                      chat_template_kwargs={"enable_thinking": False})
    secs = time.time() - t0
    gen = sum(len(c.token_ids) for o in outs for c in o.outputs)
    prm = sum(len(o.prompt_token_ids) for o in outs)
    os.makedirs(out_dir, exist_ok=True)
    with open(f"{out_dir}/specpath_nofallback.jsonl", "w", encoding="utf-8") as f:
        for q, o in zip(questions, outs):
            d = [{"answer": str(parse_json(c.text).get("answer", "")), "p_yes": 1.0,
                  "truncated": c.finish_reason == "length"} for c in o.outputs]
            f.write(json.dumps({"id": q["id"], "drafts": d}, ensure_ascii=False) + "\n")
    summ = {"n": a.n, "questions": len(questions), "seconds": secs, "sec_per_q": secs / len(questions),
            "gen_tokens_per_q": gen / len(questions), "prompt_tokens_per_q": prm / len(questions)}
    json.dump(summ, open(f"{out_dir}/summary.json", "w"), indent=1)
    print(f"{a.name}: full-evidence drafts written to {out_dir} | {summ}", flush=True)


if __name__ == "__main__":
    main()
