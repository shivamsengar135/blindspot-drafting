"""Inspect HippoRAG predictions: answer shape, empties, and EM under our normaliser vs relaxed matching."""
import json, sys, re, collections
from specpath.metrics import em as our_em, normalize

for ds in sys.argv[1:]:
    rows = [json.loads(l) for l in open(f"runs/hipporag_{ds}_pred.jsonl")]
    ans = [r["answer"] or "" for r in rows]
    em = sum(our_em(a, r["gold"]) for a, r in zip(ans, rows)) / len(rows)
    contains = sum(any(normalize(g) and normalize(g) in normalize(a) for g in r["gold"]) for a, r in zip(ans, rows)) / len(rows)
    lens = collections.Counter(min(len(a.split()), 20) // 5 * 5 for a in ans)
    print(f"== {ds}: n={len(rows)} EM={em:.3f} gold-in-answer={contains:.3f} empty={sum(not a.strip() for a in ans)} len-buckets={dict(sorted(lens.items()))}")
    for r in rows[:6]:
        print("   Q:", r["question"][:90], "| A:", repr((r["answer"] or "")[:120]), "| G:", r["gold"][:2])
