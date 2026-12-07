"""Exploration round 2 on top of choose.jsonl candidates (same candidate sets, full graph-path evidence):
  cot3   : MC with reasoning over 3 candidate orders (orig, reversed, rotated), majority vote
  cotcite: MC with reasoning where each candidate lists the evidence tags its drafts cited
  chain  : per-candidate chain check: trace the chain that would lead to the candidate, then valid yes/no
Writes runs/results/<name>/choose2.jsonl."""
import argparse
import json
from collections import Counter

from specpath.metrics import normalize

LET = "ABCDEFGH"
COT_SCHEMA = {"type": "object", "properties": {"reasoning": {"type": "string"}, "choice": {"type": "string"}},
              "required": ["reasoning", "choice"]}
CHAIN_SCHEMA = {"type": "object", "properties": {"chain": {"type": "string"}, "valid": {"type": "string", "enum": ["yes", "no"]}},
                "required": ["chain", "valid"]}

MC_COT = """Answer the question using the evidence below.
{evidence}

Question: {q}

Candidate answers:
{options}

Exactly one candidate is most likely correct. Follow the chain of relations in the evidence hop by hop (use background knowledge only for a missing link), checking each candidate against the chain.
Return JSON: {{"reasoning": "...", "choice": "<letter>"}}"""

MC_CITE = """Answer the question using the evidence below. Evidence items are tagged [P#] (graph paths) or [D#] (passages).
{evidence}

Question: {q}

Candidate answers (with the evidence items other readers relied on):
{options}

Exactly one candidate is most likely correct. Check each candidate's cited evidence: does it form a complete chain from the question's entities to the candidate, matching every relation the question asks for? Prefer the candidate whose chain is complete and correct.
Return JSON: {{"reasoning": "...", "choice": "<letter>"}}"""

CHAIN = """Evidence:
{evidence}

Question: {q}
Candidate answer: {a}

Write the chain of hops (entity --relation--> entity) that would connect the question's entities to the candidate answer, using the evidence (background knowledge only for a missing link). Then judge: does this chain answer exactly what the question asks, with every hop correct?
Return JSON: {{"chain": "...", "valid": "yes" or "no"}}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    import os
    from types import SimpleNamespace

    from specpath.index import Embedder, load_index
    from specpath.llm import LLM
    from specpath.methods import SYSTEM, Pipeline

    L = lambda p: {json.loads(l)["id"]: json.loads(l) for l in open(p, encoding="utf-8")}
    questions, corpus, graph = load_index(f"runs/index/{a.name}")
    recs = [json.loads(l) for l in open(f"runs/results/{a.name}/choose.jsonl", encoding="utf-8")]
    dp = f"runs/results_distilled/{a.name}/specpath_nofallback.jsonl"
    drafts = L(dp if os.path.exists(dp) else f"runs/results_distilled/{a.name}/specpath.jsonl")
    V = LLM("Qwen/Qwen2.5-7B-Instruct", 0.80, "fp8", kv_gb=8.0)
    emb = Embedder()
    cfg = SimpleNamespace(num_drafts=4, top_paths=12, max_hops=3, dense_k=10, text_clusters=3, dense_seeds=2, hop_cost=0.4)
    P = Pipeline(questions, corpus, graph, emb, V, V, cfg)
    P.prepare()
    cot, cite, chain = [], [], []
    for i, (q, r) in enumerate(zip(questions, recs)):
        assert q["id"] == r["id"]
        cs = r["cands"][:len(LET)]
        if len(cs) < 2:
            continue
        ev = P.full_evidence(i)
        k = len(cs)
        for perm in (list(range(k)), list(range(k))[::-1], list(range(1, k)) + [0]):
            opts = "\n".join(f"{LET[j]}. {cs[p]['answer']}" for j, p in enumerate(perm))
            cot.append((i, perm, MC_COT.format(evidence=ev, q=q["question"], options=opts)))
        cited = {}
        for d in drafts.get(q["id"], {}).get("drafts", []):
            cited.setdefault(normalize(d["answer"]), set()).update(d.get("cited") or [])
        opts = "\n".join(f"{LET[j]}. {c['answer']}" + (f"  (cited: {', '.join(sorted(cited[c['key']]))})" if cited.get(c["key"]) else "")
                         for j, c in enumerate(cs))
        cite.append((i, MC_CITE.format(evidence=ev, q=q["question"], options=opts)))
        for j, c in enumerate(cs):
            chain.append((i, j, CHAIN.format(evidence=ev, q=q["question"], a=c["answer"])))
    print(f"{a.name}: {len(cite)} multi-candidate questions", flush=True)
    votes = {}
    for (i, perm, _), g in zip(cot, V.generate_json([p for _, _, p in cot], COT_SCHEMA, max_tokens=320, system=SYSTEM)):
        ch = str(g.data.get("choice", "")).strip().strip("()").upper()[:1]
        if ch in LET[:len(perm)]:
            votes.setdefault(i, Counter())[perm[LET.index(ch)]] += 1
    for (i, _), g in zip(cite, V.generate_json([p for _, p in cite], COT_SCHEMA, max_tokens=320, system=SYSTEM)):
        ch = str(g.data.get("choice", "")).strip().strip("()").upper()[:1]
        for j, c in enumerate(recs[i]["cands"][:len(LET)]):
            c["cotcite"] = 1.0 if ch == LET[j] else 0.0
    outs = V.generate_json([p for _, _, p in chain], CHAIN_SCHEMA, max_tokens=256, system=SYSTEM, logprobs=True)
    for (i, j, _), g in zip(chain, outs):
        recs[i]["cands"][j]["chain"] = 1.0 if str(g.data.get("valid", "")).lower().startswith("y") else 0.0
    for i, v in votes.items():
        for j, c in enumerate(recs[i]["cands"][:len(LET)]):
            c["cot3"] = v.get(j, 0) / 3
    with open(f"runs/results/{a.name}/choose2.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
    print("tokens", V.stats, flush=True)


if __name__ == "__main__":
    main()
