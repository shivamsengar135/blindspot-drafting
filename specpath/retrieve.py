"""Retrieval: dense passages, query-entity linking, and PathRAG-style flow-pruned relational
path search (re-implementation, query-aware), plus evidence grouping for drafting."""
import math
from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans

from .metrics import normalize

QENT_PROMPT = """List the named entities (people, works, places, organisations, dates, titles) mentioned in the question.
Question: {q}
Return JSON: {{"entities": ["...", "..."]}}"""
QENT_SCHEMA = {"type": "object", "properties": {"entities": {"type": "array", "items": {"type": "string"}, "maxItems": 8}},
               "required": ["entities"]}


@dataclass
class Path:
    nodes: list
    edges: list
    flow: float
    rel: float  # mean edge relevance to the question
    hits_seed: bool = False

    @property
    def score(self):
        return self.rel + 0.05 * math.log(max(self.flow, 1e-9)) + (0.1 if self.hits_seed else 0.0)


def dense_passages(q_emb, graph, k):
    sims = graph["passage_emb"].astype(np.float32) @ q_emb.astype(np.float32)
    return np.argsort(-sims)[:k].tolist()


def link_entities(ent_lists, q_embs, graph, emb, k_per=2, thr=0.8):
    """Map each question's extracted entities to graph nodes (exact match, then embedding)."""
    flat = [e for ents in ent_lists for e in ents]
    flat_emb = emb(flat) if flat else np.zeros((0, graph["node_emb"].shape[1]), np.float16)
    node_emb = graph["node_emb"].astype(np.float32)
    seeds, i = [], 0
    for ents, qe in zip(ent_lists, q_embs):
        s = []
        for e in ents:
            if not any(c.isupper() or c.isdigit() for c in e):  # generic words ("director", "father")
                i += 1
                continue
            nid = graph["name2id"].get(normalize(e))
            if nid is not None:
                s.append(nid)
            sims = node_emb @ flat_emb[i].astype(np.float32)
            s += [int(j) for j in np.argsort(-sims)[:k_per] if sims[j] >= thr]
            i += 1
        if not s:  # fallback: nodes closest to the whole question
            sims = node_emb @ qe.astype(np.float32)
            s = np.argsort(-sims)[:3].tolist()
        seeds.append(list(dict.fromkeys(s)))
    return seeds


def path_search(seeds, q_emb, graph, max_hops=3, beam=40, branch=15, alpha=0.8, theta=1e-4, top_n=12):
    """Beam search from seed nodes. Resource flows like PathRAG (alpha * flow / degree);
    each path is scored by mean edge relevance to the question plus a flow prior."""
    rel = graph["edge_emb"].astype(np.float32) @ q_emb.astype(np.float32)
    adj, seedset = graph["adj"], set(seeds)
    frontier = [Path([s], [], 1.0, 0.0) for s in seeds]
    found = {}
    for _ in range(max_hops):
        cand = []
        for p in frontier:
            u = p.nodes[-1]
            nbrs = sorted(adj[u], key=lambda ne: -rel[ne[1]])[:branch]
            deg = max(1, len(adj[u]))
            for v, eid in nbrs:
                if v in p.nodes:
                    continue
                flow = alpha * p.flow / deg
                if flow < theta:
                    continue
                n = len(p.edges)
                q = Path(p.nodes + [v], p.edges + [eid], flow, (p.rel * n + float(rel[eid])) / (n + 1),
                         p.hits_seed or (v in seedset))
                cand.append(q)
        cand.sort(key=lambda x: -x.score)
        frontier = cand[:beam]
        for q in frontier:
            key = frozenset(q.edges)
            if key not in found or found[key].score < q.score:
                found[key] = q
    return sorted(found.values(), key=lambda x: -x.score)[:top_n]


def chain_search(seeds, q_emb, graph, max_hops=3, beam=60, branch=12, hop_cost=0.3, top_n=12, min_multi=6,
                 complete=8):
    """Chain-aware path retrieval (ours). Differences from flow-based PathRAG scoring:
    - additive score sum(rel(e) - hop_cost): a relevant extra hop raises the score instead of diluting a mean,
      so complete multi-hop chains (film -> director -> mother) can outrank their 1-hop prefixes;
    - synonym ("same as") edges are free;
    - terminal completion: the best 1-hop paths are always extended by their best next edge;
    - a length quota keeps >= min_multi multi-hop chains in the final set."""
    rel = graph["edge_emb"].astype(np.float32) @ q_emb.astype(np.float32)
    edges, adj, seedset = graph["edges"], graph["adj"], set(seeds)
    gain = lambda eid: 0.0 if edges[eid][4] == "syn" else float(rel[eid]) - hop_cost

    def extend(p, v, eid):
        return Path(p.nodes + [v], p.edges + [eid], 1.0, p.rel + gain(eid), p.hits_seed or (v in seedset))

    frontier = [Path([s], [], 1.0, 0.0) for s in seeds]
    found = {}
    for _ in range(max_hops):
        cand = []
        for p in frontier:
            for v, eid in sorted(adj[p.nodes[-1]], key=lambda ne: -rel[ne[1]])[:branch]:
                if v not in p.nodes:
                    cand.append(extend(p, v, eid))
        cand.sort(key=lambda x: -x.rel)
        frontier = cand[:beam]
        for q in frontier:
            k = frozenset(q.edges)
            if k not in found or found[k].rel < q.rel:
                found[k] = q
    paths = sorted(found.values(), key=lambda x: -x.rel)
    for p in [p for p in paths if len(p.edges) == 1][:complete]:  # terminal completion
        nxt = [(v, e) for v, e in adj[p.nodes[-1]] if v not in p.nodes]
        if nxt:
            v, e = max(nxt, key=lambda ne: rel[ne[1]])
            q = extend(p, v, e)
            found.setdefault(frozenset(q.edges), q)
    paths = sorted(found.values(), key=lambda x: -x.rel)
    multi = [p for p in paths if len(p.edges) >= 2][:min_multi]
    rest = [p for p in paths if p not in multi]
    return sorted(multi + rest[: max(0, top_n - len(multi))], key=lambda x: -x.rel)


def path_text(p: Path, graph, pid: int):
    names, edges = graph["names"], graph["edges"]
    parts = [names[p.nodes[0]]]
    for u, eid in zip(p.nodes[1:], p.edges):
        a, b, r = edges[eid][:3]
        arrow = f" --[{r}]--> " if b == u else f" <--[{r}]-- "
        parts.append(arrow + names[u])
    return f"[P{pid}] " + "".join(parts)


def path_passages(paths, graph):
    out = []
    for p in paths:
        for eid in p.edges:
            pid = graph["edges"][eid][3]
            if pid >= 0 and pid not in out:
                out.append(pid)
    return out


def path_embedding(p: Path, graph):
    return graph["edge_emb"][p.edges].astype(np.float32).mean(0)


def group_paths(paths, graph, m=4, max_per_group=5, how="cluster", seed=0):
    """Partition paths into <= m evidence groups. 'cluster' = KMeans on path embeddings so each
    group is a coherent reasoning hypothesis; 'random' = ablation."""
    if not paths:
        return []
    m = min(m, len(paths))
    if how == "random" or m == 1:
        rng = np.random.default_rng(seed)
        labels = rng.integers(0, m, len(paths)) if m > 1 else np.zeros(len(paths), int)
    else:
        X = np.stack([path_embedding(p, graph) for p in paths])
        labels = KMeans(n_clusters=m, n_init=4, random_state=seed).fit_predict(X)
    groups = [[i for i in range(len(paths)) if labels[i] == g][:max_per_group] for g in range(m)]
    return [g for g in groups if g]
