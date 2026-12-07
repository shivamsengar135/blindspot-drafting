"""Methods: naive dense RAG, PathRAG-style, Speculative RAG (text), and SpecPath-RAG (ours).
Every method is fully batched across questions so the GPU runs large batches."""
import math
import os
import time
from collections import Counter

import numpy as np
from sklearn.cluster import KMeans

from . import retrieve as R
from .metrics import normalize

SYSTEM = "You are a careful question-answering assistant. Output only valid JSON."
# Reader JSON budget. Default 384 (all main runs); READER_MAX_TOKENS raises it for verbose readers (Granite sensitivity run).
READER_MAX_TOKENS = int(os.environ.get("READER_MAX_TOKENS", 384))

GUESS = ("If the evidence is incomplete, combine it with your own knowledge and still give your single best guess - "
         "never answer 'unknown', 'none' or 'not provided'. Answer in the form the question asks for.")

ANSWER_PROMPT = """Answer the question using the evidence below.
{evidence}

Question: {q}
Think step by step in a few sentences, then give the final answer as a short phrase (an entity, date, number, or yes/no) - not a sentence.
""" + GUESS + """
Return JSON: {{"reasoning": "...", "answer": "..."}}"""

DRAFT_PROMPT = """Answer the question using the evidence below. Evidence items are tagged [P#] (graph paths) or [D#] (passages).
{evidence}

Question: {q}
Give a short reasoning chain, list the evidence tags you relied on, and the final answer as a short phrase (an entity, date, number, or yes/no).
""" + GUESS + """
Return JSON: {{"reasoning": "...", "cited": ["P1", "D2"], "answer": "..."}}"""

# Ours: the verifier sees ALL evidence retrieved for the question (shared prefix -> prefix-cached),
# so a draft built from one evidence group is judged against the full picture.
VERIFY_PROMPT = """Evidence:
{evidence}

Question: {q}
Proposed reasoning: {r}
Proposed answer: {a}

Considering the evidence and your own knowledge, is the proposed answer to the question correct? Answer Yes or No."""

# Speculative RAG (Wang et al., 2024) self-reflection: verifier sees the rationale, not the documents.
SR_VERIFY_PROMPT = """Question: {q}
Rationale: {r}
Answer: {a}

Do you think the rationale supports the answer to the question? Answer Yes or No."""

ANSWER_SCHEMA = {"type": "object", "properties": {"reasoning": {"type": "string"}, "answer": {"type": "string"}},
                 "required": ["reasoning", "answer"]}
DRAFT_SCHEMA = {"type": "object", "properties": {"reasoning": {"type": "string"},
                                                 "cited": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
                                                 "answer": {"type": "string"}},
                "required": ["reasoning", "cited", "answer"]}


def _clip(text, words=120):
    w = text.split()
    return " ".join(w[:words]) + (" ..." if len(w) > words else "")


def passages_block(pids, corpus, start=1):
    return "\n".join(f"[D{start + i}] {corpus[p]['title']}: {_clip(corpus[p]['text'])}" for i, p in enumerate(pids))


def _log(x):
    return math.log(max(x, 1e-6))


class Pipeline:
    def __init__(self, questions, corpus, graph, emb, verifier, drafter, cfg):
        self.Q, self.C, self.G, self.emb, self.V, self.D, self.cfg = questions, corpus, graph, emb, verifier, drafter, cfg
        self.timings = {}

    # ---------- shared retrieval (computed once, reused by all methods) ----------
    def prepare(self):
        t = time.time()
        qs = [q["question"] for q in self.Q]
        self.q_emb = self.emb(qs, query=True)
        ents = self.V.generate_json([R.QENT_PROMPT.format(q=q) for q in qs], R.QENT_SCHEMA, max_tokens=128, system=SYSTEM)
        ent_lists = [[e for e in (o.data.get("entities") or []) if isinstance(e, str) and e.strip()] for o in ents]
        self.seeds = R.link_entities(ent_lists, self.q_emb, self.G, self.emb)
        self.dense = [R.dense_passages(e, self.G, self.cfg.dense_k) for e in self.q_emb]
        # Hybrid seeding: topic entities (titles) of the top dense passages are also path seeds.
        n2i = self.G["name2id"]
        for s, d in zip(self.seeds, self.dense):
            for p in d[: self.cfg.dense_seeds]:
                nid = n2i.get(normalize(self.C[p]["title"]))
                if nid is not None and nid not in s:
                    s.append(nid)
        # PathRAG-style flow-pruned paths (baseline) and chain-aware paths (ours) from the same seeds.
        self.paths_flow = [R.path_search(s, e, self.G, max_hops=self.cfg.max_hops, top_n=self.cfg.top_paths)
                           for s, e in zip(self.seeds, self.q_emb)]
        self.paths_chain = [R.chain_search(s, e, self.G, max_hops=self.cfg.max_hops, top_n=self.cfg.top_paths,
                                           hop_cost=self.cfg.hop_cost) for s, e in zip(self.seeds, self.q_emb)]
        self.paths = self.paths_chain
        self.timings["prepare_s"] = time.time() - t

    def path_evidence(self, paths, ids=None, max_passages=6, extra_pids=()):
        ids = ids or list(range(1, len(paths) + 1))
        lines = [R.path_text(p, self.G, i) for p, i in zip(paths, ids)]
        pids = list(dict.fromkeys(R.path_passages(paths, self.G)[:max_passages] + list(extra_pids)))
        return "Graph paths:\n" + "\n".join(lines) + "\n\nSource passages:\n" + passages_block(pids, self.C), pids

    def full_evidence(self, qi, which="chain"):
        """All evidence for a question: every retrieved path, its passages, plus the top dense passages."""
        paths = (self.paths_chain if which == "chain" else self.paths_flow)[qi]
        return self.path_evidence(paths, max_passages=6, extra_pids=self.dense[qi][:3])[0]

    def dense_evidence(self, qi):
        """Evidence of the naive dense-RAG reader: the top-5 dense passages (retriever-robustness experiment)."""
        return passages_block(self.dense[qi][:5], self.C)

    def evidence(self, qi):
        """Evidence for force / selection calls: EVIDENCE=dense switches to the dense-RAG setting."""
        return self.dense_evidence(qi) if os.environ.get("EVIDENCE") == "dense" else self.full_evidence(qi)

    # ---------- baselines ----------
    def naive(self):
        prompts = [ANSWER_PROMPT.format(evidence=passages_block(d[:5], self.C), q=q["question"])
                   for q, d in zip(self.Q, self.dense)]
        outs = self.V.generate_json(prompts, ANSWER_SCHEMA, max_tokens=READER_MAX_TOKENS, system=SYSTEM)
        return [{"pred": str(o.data.get("answer", ""))} for o in outs]

    def pathrag(self, idx=None, which="flow"):
        """PathRAG-style: large model reads flow-pruned paths (+ passages). which='chain' = ChainRAG ablation."""
        idx = list(range(len(self.Q))) if idx is None else idx
        prompts = [ANSWER_PROMPT.format(evidence=self.full_evidence(i, which), q=self.Q[i]["question"]) for i in idx]
        outs = self.V.generate_json(prompts, ANSWER_SCHEMA, max_tokens=READER_MAX_TOKENS, system=SYSTEM)
        return [{"pred": str(o.data.get("answer", ""))} for o in outs]

    def chainrag(self, idx=None):
        """Ablation: our chain-aware retrieval + one large-model read (no drafting/verification)."""
        return self.pathrag(idx, which="chain")

    def _draft_and_verify(self, items, verify_prompt):
        """items: (question_index, draft_evidence, meta). verify_prompt(qi, reasoning, answer) -> str."""
        prompts = [DRAFT_PROMPT.format(evidence=ev, q=self.Q[qi]["question"]) for qi, ev, _ in items]
        drafts = self.D.generate_json(prompts, DRAFT_SCHEMA, max_tokens=320, system=SYSTEM, logprobs=True)
        vprompts = [verify_prompt(qi, str(d.data.get("reasoning", ""))[:800], str(d.data.get("answer", "")))
                    for (qi, _, _), d in zip(items, drafts)]
        ver = self.V.yes_prob(vprompts)
        out = [{"qi": qi, "meta": meta, "answer": str(d.data.get("answer", "")),
                "cited": [str(c) for c in (d.data.get("cited") or [])], "conf": math.exp(d.mean_logprob),
                "p_yes": v.p_yes} for (qi, _, meta), d, v in zip(items, drafts, ver)]
        # self-consistency: share of this question's drafts that give the same (normalized) answer
        by_q = {}
        for dr in out:
            by_q.setdefault(dr["qi"], []).append(normalize(dr["answer"]))
        for dr in out:
            votes = by_q[dr["qi"]]
            dr["agree"] = Counter(votes)[normalize(dr["answer"])] / len(votes)
        return out

    def specrag_items(self):
        """Speculative RAG subsets: cluster the top passages, each subset takes one passage per cluster."""
        cfg, items = self.cfg, []
        for qi, d in enumerate(self.dense):
            X = self.G["passage_emb"][d].astype(np.float32)
            k = min(cfg.text_clusters, len(d))
            lab = KMeans(n_clusters=k, n_init=4, random_state=0).fit_predict(X) if k > 1 else np.zeros(len(d), int)
            rng = np.random.default_rng(qi)
            for _ in range(cfg.num_drafts):
                sub = [int(rng.choice([p for p, l in zip(d, lab) if l == c])) for c in range(k)]
                items.append((qi, passages_block(sub, self.C), {}))
        return items

    def specpath_items(self, grouping="cluster"):
        """One draft item per evidence group of chain paths (+ their source passages)."""
        items = []
        for qi, paths in enumerate(self.paths):
            for g in R.group_paths(paths, self.G, m=self.cfg.num_drafts, how=grouping, seed=qi):
                gp, gid = [paths[i] for i in g], [i + 1 for i in g]
                ev, pids = self.path_evidence(gp, gid, max_passages=4)
                items.append((qi, ev, {"gid": gid, "pids": pids}))
        return items

    def specrag_text(self):
        """Speculative RAG (Wang et al. 2024): cluster top passages, build subsets that take one
        passage per cluster, draft each subset with the small LM, score = drafter prob x self-reflection."""
        cfg, items = self.cfg, []
        for qi, d in enumerate(self.dense):
            X = self.G["passage_emb"][d].astype(np.float32)
            k = min(cfg.text_clusters, len(d))
            lab = KMeans(n_clusters=k, n_init=4, random_state=0).fit_predict(X) if k > 1 else np.zeros(len(d), int)
            rng = np.random.default_rng(qi)
            for _ in range(cfg.num_drafts):
                sub = [int(rng.choice([p for p, l in zip(d, lab) if l == c])) for c in range(k)]
                items.append((qi, passages_block(sub, self.C), {}))
        vp = lambda qi, r, a: SR_VERIFY_PROMPT.format(q=self.Q[qi]["question"], r=r, a=a)
        res = [{"pred": "", "drafts": []} for _ in self.Q]
        for dr in self._draft_and_verify(items, vp):
            dr["score"] = _log(dr["conf"]) + _log(dr["p_yes"])
            res[dr["qi"]]["drafts"].append(dr)
        for r in res:
            if r["drafts"]:
                r["pred"] = max(r["drafts"], key=lambda x: x["score"])["answer"]
        return res

    # ---------- ours ----------
    def structural_score(self, answer, cited, group_paths, group_ids, pids):
        """Graph-grounded check: is the answer an entity on a cited relational chain from a
        question seed? 1.0 = on the chain, 0.6 = only in the passages, 0.2 = ungrounded."""
        a = normalize(answer)
        tags = {f"P{i}" for i in group_ids} | {f"D{i + 1}" for i in range(len(pids))}
        cited_ok = [c for c in cited if c in tags]
        penalty = 0.8 if any(c not in tags for c in cited) else 1.0
        if a in ("yes", "no"):
            return (1.0 if cited_ok else 0.6) * penalty
        use = [p for p, i in zip(group_paths, group_ids) if f"P{i}" in cited_ok] or group_paths
        names = {normalize(self.G["names"][n]) for p in use for n in p.nodes}
        if a and any(a == n or (len(a) > 3 and (a in n or n in a) and len(n) > 3) for n in names):
            return 1.0 * penalty
        text = normalize(" ".join(self.C[p]["text"] for p in pids))
        return (0.6 if a and a in text else 0.2) * penalty

    def specpath(self, use_struct=True, use_fallback=True, use_vote=True, grouping="cluster"):
        cfg, items = self.cfg, []
        for qi, paths in enumerate(self.paths):
            for g in R.group_paths(paths, self.G, m=cfg.num_drafts, how=grouping, seed=qi):
                gp, gid = [paths[i] for i in g], [i + 1 for i in g]
                ev, pids = self.path_evidence(gp, gid, max_passages=4)
                items.append((qi, ev, {"gid": gid, "pids": pids}))
        full = {}
        if cfg.verify == "full":  # verifier re-reads all evidence (strict, ~4x verifier tokens)
            vp = lambda qi, r, a: VERIFY_PROMPT.format(evidence=full.setdefault(qi, self.full_evidence(qi)),
                                                       q=self.Q[qi]["question"], r=r, a=a)
        else:  # rationale-based self-reflection (cheap); grounding is checked structurally instead
            vp = lambda qi, r, a: SR_VERIFY_PROMPT.format(q=self.Q[qi]["question"], r=r, a=a)
        res = [{"pred": "", "drafts": [], "fallback": False} for _ in self.Q]
        for dr in self._draft_and_verify(items, vp):
            gp = [self.paths[dr["qi"]][i - 1] for i in dr["meta"]["gid"]]
            s = self.structural_score(dr["answer"], dr["cited"], gp, dr["meta"]["gid"], dr["meta"]["pids"]) if use_struct else 1.0
            dr["struct"] = s
            dr["score"] = (cfg.w_conf * _log(dr["conf"]) + cfg.w_pyes * _log(dr["p_yes"]) + cfg.w_struct * _log(s)
                           + (cfg.w_vote * _log(dr["agree"]) if use_vote else 0.0))
            res[dr["qi"]]["drafts"].append(dr)
        need = []
        for qi, r in enumerate(res):
            if r["drafts"]:
                best = max(r["drafts"], key=lambda x: x["score"])
                r["pred"] = best["answer"]
                if use_fallback and best["score"] < cfg.tau:
                    need.append(qi)
            elif use_fallback:
                need.append(qi)
        if need:  # adaptive fallback: large model reads all evidence
            for qi, o in zip(need, self.chainrag(need)):
                res[qi]["pred"], res[qi]["fallback"] = o["pred"], True
        for r in res:
            for d in r["drafts"]:
                d.pop("meta", None)
        return res
