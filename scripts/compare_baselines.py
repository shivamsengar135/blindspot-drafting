"""Compare official baselines (HippoRAG 2 / PropRAG, same Qwen2.5-7B reader) with our methods on our test sets.
Baseline answers are often full sentences (their QA prompts target 70B models), so EM alone is unfair to
them: we report EM, F1 and containment accuracy (Acc) for every method, all against our gold aliases, with
paired bootstrap p-values (rule > baseline). Usage: python -m scripts.compare_baselines [tag]"""
import json
import os
import sys

from scripts.gate_explore import FIXED_RULE, a2d, boot, load, rule
from specpath.metrics import acc, em, f1

DS = {"2wiki": "2wiki_1000", "musique": "musique_1000", "hotpotqa": "hotpotqa_1000"}
HDIR = os.path.expanduser("~/baselines/HippoRAG/reproduce/dataset")


def baseline_preds(system, ds):
    p = f"runs/{system}_ours_{ds}_pred.jsonl"
    if not os.path.exists(p):
        return None
    samples = json.load(open(f"{HDIR}/ours_{ds}.json", encoding="utf-8"))
    out = {}
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        s = samples[r["idx"]]
        assert s["question"] == r["question"], (ds, r["idx"])
        out[s["id"]] = r["answer"] or ""
    return out


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else ""
    print(f"drafter: {'complementary' if tag == '_comp' else 'standard'}")
    for ds, name in DS.items():
        rows = load(name, tag)
        ids = [c["id"] for c, _, _ in rows]
        gold = [c["gold"] for c, _, _ in rows]
        sys_preds = {
            "reader": [c["reader"] for c, _, _ in rows],
            "A2D": [a2d(c, f, d) for c, f, d in rows],
            "rule": [rule(c, f, d, *FIXED_RULE) for c, f, d in rows],
        }
        for b in ("hipporag", "proprag"):
            bp = baseline_preds(b, ds)
            if bp is not None:
                missing = sum(i not in bp for i in ids)
                sys_preds[b] = [bp.get(i, "") for i in ids]
                if missing:
                    print(f"   [{b}] {missing} ids missing on {ds}")
        print(f"== {ds} (n={len(ids)})")
        scores = {m: {k: [fn(p, g) for p, g in zip(ps, gold)] for k, fn in (("EM", em), ("F1", f1), ("Acc", acc))}
                  for m, ps in sys_preds.items()}
        for m, sc in scores.items():
            line = " | ".join(f"{k} {100 * sum(v) / len(v):5.1f}" for k, v in sc.items())
            if m in ("hipporag", "proprag"):
                line += " | p(rule>%s): " % m + " ".join(
                    f"{k} {boot([x - y for x, y in zip(scores['rule'][k], sc[k])]):.3f}" for k in sc)
            print(f"   {m:9s} {line}")


if __name__ == "__main__":
    main()
