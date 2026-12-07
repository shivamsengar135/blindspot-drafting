"""Drafter distillation data (Speculative RAG recipe): the 7B teacher sees a draft's evidence subset
plus the gold answer and writes the rationale/citations; the 3B drafter is later trained to produce it
WITHOUT the answer. Questions come from the dev pool at offset >= 1300, disjoint from the test set
(0-999) and the tuning set (1000-1299).
Example: python -m scripts.distill_data --index runs/index/2wiki_400_o1300 --out runs/distill/2wiki.jsonl"""
import argparse
import json
import os
from types import SimpleNamespace

from specpath.metrics import normalize

TEACH = """Answer the question using the evidence below. Evidence items are tagged [P#] (graph paths) or [D#] (passages).
{evidence}

Question: {q}
The correct final answer is: {gold}
Write the short reasoning chain a careful reader would follow from the evidence to this answer, and list the evidence tags it relies on.
If the evidence does not contain the needed fact, say in one sentence which fact is missing and that the answer comes from background knowledge.
Return JSON: {{"reasoning": "...", "cited": ["P1", "D2"], "answer": "{gold}"}}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher", default="Qwen/Qwen2.5-7B-Instruct")
    a = ap.parse_args()
    from specpath.index import Embedder, load_index
    from specpath.llm import LLM
    from specpath.methods import DRAFT_PROMPT, DRAFT_SCHEMA, SYSTEM, Pipeline

    questions, corpus, graph = load_index(a.index)
    T = LLM(a.teacher, 0.80, "fp8", kv_gb=8.0)
    emb = Embedder()
    cfg = SimpleNamespace(num_drafts=4, top_paths=12, max_hops=3, dense_k=10, text_clusters=3, dense_seeds=2, hop_cost=0.4)
    P = Pipeline(questions, corpus, graph, emb, T, T, cfg)
    P.prepare()
    items = [(qi, ev, "path") for qi, ev, _ in P.specpath_items()] + [(qi, ev, "text") for qi, ev, _ in P.specrag_items()]
    golds = [q["answers"][0] for q in questions]
    prompts = [TEACH.format(evidence=ev, q=questions[qi]["question"], gold=golds[qi]) for qi, ev, _ in items]
    outs = T.generate_json(prompts, DRAFT_SCHEMA, max_tokens=320, system=SYSTEM)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    kept = in_ev = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for (qi, ev, kind), o in zip(items, outs):
            r = o.data or {}
            if not isinstance(r.get("reasoning"), str) or not r["reasoning"].strip():
                continue
            target = {"reasoning": r["reasoning"].strip()[:900],
                      "cited": [str(c) for c in (r.get("cited") or [])][:8], "answer": golds[qi]}
            has = normalize(golds[qi]) in normalize(ev)
            in_ev += has
            kept += 1
            f.write(json.dumps({"qid": questions[qi]["id"], "kind": kind, "gold_in_evidence": has, "system": SYSTEM,
                                "prompt": DRAFT_PROMPT.format(evidence=ev, q=questions[qi]["question"]),
                                "target": json.dumps(target, ensure_ascii=False)}, ensure_ascii=False) + "\n")
    print(f"{a.index}: {kept}/{len(items)} examples kept, gold in evidence {100 * in_ev / max(kept, 1):.0f}%")


if __name__ == "__main__":
    main()
