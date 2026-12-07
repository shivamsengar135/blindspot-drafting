"""Baseline for the abstention cascade: on the questions where the 7B single read abstained,
re-ask the SAME 7B with the same evidence and an instruction that forbids abstaining.
Example: python -m scripts.force_answer --name 2wiki_1000"""
import argparse
import json

from specpath.metrics import em, f1, normalize

FORCE = ("\nIMPORTANT: 'unknown', 'none', 'not mentioned' or similar are NOT allowed. Follow the chain of relations "
         "in the evidence hop by hop; if a link is missing, fill it with your best guess from background knowledge. "
         "Always output one concrete answer.")
AB = {"unknown", "none", "not provided", "not mentioned", "n/a", "no information", ""}


def is_ab(p):
    return normalize(p) in AB or "not " in p.lower()[:12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    from types import SimpleNamespace

    from specpath.index import Embedder, load_index
    from specpath.llm import LLM
    from specpath.methods import ANSWER_PROMPT, ANSWER_SCHEMA, READER_MAX_TOKENS, SYSTEM, Pipeline

    questions, corpus, graph = load_index(f"runs/index/{a.name}")
    import os
    RES = os.environ.get("RES", "runs/results")
    base = {json.loads(l)["id"]: json.loads(l) for l in open(f"{RES}/{a.name}/chainrag.jsonl", encoding="utf-8")}
    rq = os.environ.get("READER_QUANT", "fp8")
    V = LLM(os.environ.get("READER", "Qwen/Qwen2.5-7B-Instruct"), 0.80, None if rq == "none" else rq, kv_gb=8.0)
    emb = Embedder()
    cfg = SimpleNamespace(num_drafts=4, top_paths=12, max_hops=3, dense_k=10, text_clusters=3, dense_seeds=2, hop_cost=0.4)
    P = Pipeline(questions, corpus, graph, emb, V, V, cfg)
    P.prepare()
    idx = [i for i, q in enumerate(questions) if is_ab(base[q["id"]]["pred"])]
    prompts = [ANSWER_PROMPT.format(evidence=P.evidence(i), q=questions[i]["question"]) + FORCE for i in idx]
    outs = V.generate_json(prompts, ANSWER_SCHEMA, max_tokens=READER_MAX_TOKENS, system=SYSTEM)
    forced = {questions[i]["id"]: str(o.data.get("answer", "")) for i, o in zip(idx, outs)}
    e0 = e1 = f0 = f1s = 0
    rows = []
    for q in questions:
        b = base[q["id"]]
        p = forced.get(q["id"], b["pred"])
        e0 += em(b["pred"], b["gold"]); e1 += em(p, b["gold"]); f0 += f1(b["pred"], b["gold"]); f1s += f1(p, b["gold"])
        rows.append({"id": q["id"], "pred": p, "gold": b["gold"], "forced": q["id"] in forced})
    with open(f"{RES}/{a.name}/force_answer.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    n = len(questions)
    still = sum(is_ab(v) for v in forced.values())
    print(f"{a.name}: single read EM {100 * e0 / n:.1f} F1 {100 * f0 / n:.1f} | force-answer EM {100 * e1 / n:.1f} "
          f"F1 {100 * f1s / n:.1f} | re-asked {len(idx)}, still abstaining {still}", flush=True)


if __name__ == "__main__":
    main()
