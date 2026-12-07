"""Graph indexing: LLM OpenIE -> entity graph with synonym edges, plus dense embeddings
for passages, entity nodes and triples (edges)."""
import json
import os
import pickle

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from .metrics import normalize

OPENIE_SYSTEM = "You are an information-extraction system. Output only valid JSON."
OPENIE_PROMPT = """Extract knowledge-graph triples from the passage.
Rules:
- Each triple is [subject, relation, object]. Subjects and objects are concise named entities, dates, numbers or short noun phrases.
- Resolve pronouns to the entity they refer to (the passage title is "{title}").
- Cover every factual statement; prefer 3-15 triples.

Passage title: {title}
Passage: {text}

Return JSON: {{"triples": [["subject", "relation", "object"], ...]}}"""

TRIPLE_SCHEMA = {
    "type": "object",
    "properties": {"triples": {"type": "array", "maxItems": 20,
                               "items": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 3}}},
    "required": ["triples"],
}


class Embedder:
    def __init__(self, model="BAAI/bge-base-en-v1.5"):
        self.m = SentenceTransformer(model, device="cuda" if torch.cuda.is_available() else "cpu")
        self.m.half()

    def __call__(self, texts, query=False, bs=256):
        if query:
            texts = ["Represent this sentence for searching relevant passages: " + t for t in texts]
        return self.m.encode(texts, batch_size=bs, normalize_embeddings=True, convert_to_numpy=True,
                             show_progress_bar=len(texts) > 2000).astype(np.float16)


def openie(llm, corpus):
    prompts = [OPENIE_PROMPT.format(title=p["title"], text=p["text"][:3000]) for p in corpus]
    outs = llm.generate_json(prompts, TRIPLE_SCHEMA, max_tokens=700, system=OPENIE_SYSTEM)
    triples = []
    for p, o in zip(corpus, outs):
        for t in o.data.get("triples", []) or []:
            if isinstance(t, list) and len(t) == 3 and all(isinstance(x, str) and x.strip() for x in t):
                triples.append((t[0].strip(), t[1].strip(), t[2].strip(), p["id"]))
    return triples


def build_graph(triples, corpus, emb: Embedder, syn_threshold=0.9):
    name2id, names = {}, []

    def node(s):
        k = normalize(s) or s.lower()
        if k not in name2id:
            name2id[k] = len(names)
            names.append(s)
        return name2id[k]

    # Passage titles are always nodes, so every passage is reachable from its topic entity.
    for p in corpus:
        node(p["title"])
    edges = []  # (src, dst, relation, passage_id, kind)
    for s, r, o, pid in triples:
        a, b = node(s), node(o)
        if a != b:
            edges.append((a, b, r, pid, "fact"))

    node_emb = emb(names)
    # Synonym edges (HippoRAG-style) between near-duplicate entity names.
    x = torch.tensor(node_emb, device="cuda" if torch.cuda.is_available() else "cpu")
    for i in range(0, len(names), 4096):
        sims = x[i:i + 4096] @ x.T
        sims[torch.arange(sims.shape[0]), torch.arange(i, i + sims.shape[0])] = 0  # ignore self
        vals, idx = sims.topk(min(5, len(names)), dim=1)
        for r, (vs, js) in enumerate(zip(vals.tolist(), idx.tolist())):
            for v, j in zip(vs, js):
                if v >= syn_threshold and i + r < j:
                    edges.append((i + r, j, "same as", -1, "syn"))

    edge_text = [f"{names[a]} {r} {names[b]}" for a, b, r, _, _ in edges]
    edge_emb = emb(edge_text)
    passage_emb = emb([f"{p['title']}: {p['text']}" for p in corpus])
    adj = [[] for _ in names]
    for eid, (a, b, *_rest) in enumerate(edges):
        adj[a].append((b, eid))
        adj[b].append((a, eid))
    return {"names": names, "name2id": name2id, "edges": edges, "adj": adj,
            "node_emb": node_emb, "edge_emb": edge_emb, "passage_emb": passage_emb}


def save(out_dir, questions, corpus, triples, graph):
    os.makedirs(out_dir, exist_ok=True)
    with open(f"{out_dir}/questions.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in questions)
    with open(f"{out_dir}/corpus.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in corpus)
    with open(f"{out_dir}/triples.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(t, ensure_ascii=False) + "\n" for t in triples)
    with open(f"{out_dir}/graph.pkl", "wb") as f:
        pickle.dump(graph, f)


def load_index(out_dir):
    with open(f"{out_dir}/questions.jsonl", encoding="utf-8") as f:
        questions = [json.loads(l) for l in f]
    with open(f"{out_dir}/corpus.jsonl", encoding="utf-8") as f:
        corpus = [json.loads(l) for l in f]
    with open(f"{out_dir}/graph.pkl", "rb") as f:
        graph = pickle.load(f)
    return questions, corpus, graph
