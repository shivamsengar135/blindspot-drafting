"""Equal-compute baseline ("self-drafting"): instead of 3B drafts, the READER itself samples N extra answers
(temperature 0.7, top-p 0.95, same prompt and evidence as its greedy read). The samples are written in the drafts
format, so the same MC-CoT selection + agreement gate can run on them (scripts.choose --tag _self), and
self-consistency (majority vote over greedy + samples) is computed offline (scripts.equal_compute).
Writes <dirname(RES)>/results_self/<name>/specpath_nofallback.jsonl and summary.json (tokens, seconds).
Usage: python -m scripts.self_samples --name 2wiki_1000 [--n 4]"""
import argparse
import json
import os
import time
from collections import Counter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--tag", default="_self", help="output dir results<tag> (e.g. _self16 for the 16-sample SC curve)")
    a = ap.parse_args()
    from types import SimpleNamespace

    from specpath.index import Embedder, load_index
    from specpath.llm import LLM, _convs, parse_json
    from specpath.methods import ANSWER_PROMPT, ANSWER_SCHEMA, READER_MAX_TOKENS, SYSTEM, Pipeline
    from specpath.metrics import normalize
    from vllm import SamplingParams

    RES = os.environ.get("RES", "runs/results")
    out_dir = os.path.join(os.path.dirname(RES.rstrip("/")), f"results{a.tag}", a.name)
    questions, corpus, graph = load_index(f"runs/index/{a.name}")
    rq = os.environ.get("READER_QUANT", "fp8")
    V = LLM(os.environ.get("READER", "Qwen/Qwen2.5-7B-Instruct"), 0.80, None if rq == "none" else rq, kv_gb=8.0)
    emb = Embedder()
    cfg = SimpleNamespace(num_drafts=4, top_paths=12, max_hops=3, dense_k=10, text_clusters=3, dense_seeds=2, hop_cost=0.4)
    P = Pipeline(questions, corpus, graph, emb, V, V, cfg)
    P.prepare()
    prompts = [ANSWER_PROMPT.format(evidence=P.full_evidence(i, "chain"), q=q["question"]) for i, q in enumerate(questions)]
    try:
        from vllm.sampling_params import StructuredOutputsParams
        so = {"structured_outputs": StructuredOutputsParams(json=ANSWER_SCHEMA)}
    except ImportError:
        from vllm.sampling_params import GuidedDecodingParams
        so = {"guided_decoding": GuidedDecodingParams(json=ANSWER_SCHEMA)}
    sp = SamplingParams(n=a.n, temperature=0.7, top_p=0.95, max_tokens=READER_MAX_TOKENS, seed=0, **so)
    t0 = time.time()
    outs = V.llm.chat(_convs(prompts, SYSTEM), sampling_params=sp, use_tqdm=True,
                      chat_template_kwargs={"enable_thinking": False})
    secs = time.time() - t0
    gen = sum(len(c.token_ids) for o in outs for c in o.outputs)
    prm = sum(len(o.prompt_token_ids) for o in outs)
    os.makedirs(out_dir, exist_ok=True)
    with open(f"{out_dir}/specpath_nofallback.jsonl", "w", encoding="utf-8") as f:
        for q, o in zip(questions, outs):
            ans = [str(parse_json(c.text).get("answer", "")) for c in o.outputs]
            cnt = Counter(normalize(x) for x in ans)
            # p_yes = vote share among the samples (used only by the Abstain2Draft fallback)
            d = [{"answer": x, "p_yes": cnt[normalize(x)] / len(ans), "truncated": c.finish_reason == "length"}
                 for x, c in zip(ans, o.outputs)]
            f.write(json.dumps({"id": q["id"], "drafts": d}, ensure_ascii=False) + "\n")
    summ = {"n": a.n, "questions": len(questions), "seconds": secs, "sec_per_q": secs / len(questions),
            "gen_tokens_per_q": gen / len(questions), "prompt_tokens_per_q": prm / len(questions)}
    json.dump(summ, open(f"{out_dir}/summary.json", "w"), indent=1)
    print(f"{a.name}: self-samples written to {out_dir} | {summ}", flush=True)


if __name__ == "__main__":
    main()
