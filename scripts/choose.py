"""Exploration (new method candidate): the 7B *chooses* among candidate answers instead of generating.
Candidates = {7B single-read answer, forced answer if any} U {distilled-3B draft answers} (non-abstaining, distinct).
For questions with >= 2 candidates we score each candidate three ways, all with the full graph-path evidence:
  mc_lp : multiple choice, next-token letter probabilities, averaged over original + reversed order
  pw    : pointwise "Is <candidate> the correct answer?" P(Yes)
  mc_cot: multiple choice with a short reasoning, then the letter (JSON)
Writes runs/results/<name>/choose.jsonl with all scores; selection rules are evaluated offline.
Example: python -m scripts.choose --name 2wiki_300_o1000"""
import argparse
import json
import math
import os
import sys

from specpath.metrics import em, normalize

AB = {"unknown", "none", "not provided", "not mentioned", "n/a", "no information", ""}
LET = "ABCDEFGHIJ"  # up to 10 options (pooled drafter: reader + forced + 8 drafts); <= 8 for all earlier runs


def is_ab(p):
    return normalize(p) in AB or "not " in p.lower()[:12]


MC_PROMPT = """Answer the question using the evidence below.
{evidence}

Question: {q}

Candidate answers:
{options}

Exactly one candidate is most likely correct. Follow the chain of relations in the evidence hop by hop (use background knowledge only for a missing link). Reply with the letter of the correct candidate only."""

MC_COT_PROMPT = """Answer the question using the evidence below.
{evidence}

Question: {q}

Candidate answers:
{options}

Exactly one candidate is most likely correct. Follow the chain of relations in the evidence hop by hop (use background knowledge only for a missing link), checking each candidate against the chain.
Return JSON: {{"reasoning": "...", "choice": "<letter>"}}"""

PW_PROMPT = """Evidence:
{evidence}

Question: {q}
Candidate answer: {a}

Considering the evidence (follow the chain of relations hop by hop) and your own knowledge, is the candidate the correct answer to the question? Answer Yes or No."""

COT_SCHEMA = {"type": "object", "properties": {"reasoning": {"type": "string"}, "choice": {"type": "string"}},
              "required": ["reasoning", "choice"]}


def letter_probs(g, k):
    p = [0.0] * k
    for lp in (g._lp[0].values() if g._lp else []):
        t = (lp.decoded_token or "").strip().strip("()").upper()
        if len(t) == 1 and t in LET[:k]:
            p[LET.index(t)] += math.exp(lp.logprob)
    s = sum(p)
    return [x / s for x in p] if s > 0 else [1.0 / k] * k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--drafts", default=None, help="jsonl with logged drafts (default results_distilled/<name>/specpath_nofallback.jsonl)")
    ap.add_argument("--reader", default=os.environ.get("READER", "Qwen/Qwen2.5-7B-Instruct"))
    ap.add_argument("--quant", default=os.environ.get("READER_QUANT", "fp8"))
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    from types import SimpleNamespace

    from specpath.index import Embedder, load_index
    from specpath.llm import LLM
    from specpath.methods import SYSTEM, Pipeline

    L = lambda p: {json.loads(l)["id"]: json.loads(l) for l in open(p, encoding="utf-8")}
    questions, corpus, graph = load_index(f"runs/index/{a.name}")
    RES = os.environ.get("RES", "runs/results")  # results root (second reader: runs/r2/results)
    base = L(f"{RES}/{a.name}/chainrag.jsonl")
    fp = f"{RES}/{a.name}/force_answer.jsonl"
    force = L(fp) if os.path.exists(fp) else {}
    if a.drafts and not os.path.exists(a.drafts):  # never fall back silently when a drafts file was named
        sys.exit(f"Error: drafts file not found: {a.drafts}")
    dp = a.drafts or f"runs/results_distilled/{a.name}/specpath_nofallback.jsonl"
    if not os.path.exists(dp):
        dp = f"runs/results_distilled/{a.name}/specpath.jsonl"
    drafts = L(dp)
    V = LLM(a.reader, 0.80, None if a.quant == "none" else a.quant, kv_gb=8.0)
    emb = Embedder()
    cfg = SimpleNamespace(num_drafts=4, top_paths=12, max_hops=3, dense_k=10, text_clusters=3, dense_seeds=2, hop_cost=0.4)
    P = Pipeline(questions, corpus, graph, emb, V, V, cfg)
    P.prepare()

    recs, mc, mcr, pw, cot = [], [], [], [], []
    for i, q in enumerate(questions):
        b = base[q["id"]]
        cands, keys = [], set()
        srcs = [("reader", b["pred"])]
        if q["id"] in force and force[q["id"]].get("forced"):
            srcs.append(("force", force[q["id"]]["pred"]))
        srcs += [("draft", d["answer"]) for d in drafts.get(q["id"], {}).get("drafts", [])]
        for src, ans in srcs:
            k = normalize(ans)
            if is_ab(ans) or k in keys:
                for c in cands:
                    if c["key"] == k:
                        c["src"].append(src)
                continue
            keys.add(k)
            cands.append({"answer": ans, "key": k, "src": [src]})
        rec = {"id": q["id"], "gold": b["gold"], "reader": b["pred"], "cands": cands}
        recs.append(rec)
        if len(cands) >= 2:
            ev = P.evidence(i)
            cands = cands[:len(LET)]
            opts = "\n".join(f"{LET[j]}. {c['answer']}" for j, c in enumerate(cands))
            ropts = "\n".join(f"{LET[j]}. {c['answer']}" for j, c in enumerate(cands[::-1]))
            mc.append((len(recs) - 1, MC_PROMPT.format(evidence=ev, q=q["question"], options=opts)))
            mcr.append((len(recs) - 1, MC_PROMPT.format(evidence=ev, q=q["question"], options=ropts)))
            cot.append((len(recs) - 1, MC_COT_PROMPT.format(evidence=ev, q=q["question"], options=opts)))
            for j, c in enumerate(cands):
                pw.append((len(recs) - 1, j, PW_PROMPT.format(evidence=ev, q=q["question"], a=c["answer"])))
    print(f"{a.name}: {len(mc)} of {len(recs)} questions have >= 2 candidates", flush=True)

    outs = V._run([p for _, p in mc], V._sp(max_tokens=1, logprobs=20), SYSTEM)
    outr = V._run([p for _, p in mcr], V._sp(max_tokens=1, logprobs=20), SYSTEM)
    for (ri, _), g, gr in zip(mc, outs, outr):
        k = len(recs[ri]["cands"][:len(LET)])
        p1, p2 = letter_probs(g, k), letter_probs(gr, k)[::-1]
        for j in range(k):
            recs[ri]["cands"][j]["mc_lp"] = (p1[j] + p2[j]) / 2
            recs[ri]["cands"][j]["mc_fwd"] = p1[j]
    for (ri, j, _), g in zip(pw, V.yes_prob([p for _, _, p in pw], system=None)):
        recs[ri]["cands"][j]["pw"] = g.p_yes
    for (ri, _), g in zip(cot, V.generate_json([p for _, p in cot], COT_SCHEMA, max_tokens=int(os.environ.get("COT_MAX_TOKENS", 320)), system=SYSTEM)):
        ch = str(g.data.get("choice", "")).strip().strip("()").upper()[:1]
        for j, c in enumerate(recs[ri]["cands"][:len(LET)]):
            c["mc_cot"] = 1.0 if ch == LET[j] else 0.0
    out = f"{RES}/{a.name}/choose{a.tag}.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
    print("wrote", out, "| verifier tokens", V.stats, flush=True)


if __name__ == "__main__":
    main()
