"""Does the distilled-drafter cascade beat simply forcing the 7B to answer? Also: force first, drafter
only where the forced 7B still abstains. Paired bootstrap p-values vs force-answer."""
import json
import random
import sys

from specpath.metrics import em, normalize

AB = {"unknown", "none", "not provided", "not mentioned", "n/a", "no information", ""}


def is_ab(p):
    return normalize(p) in AB or "not " in p.lower()[:12]


def boot(diff, rng):
    n = len(diff)
    return sum(sum(diff[rng.randrange(n)] for _ in range(n)) <= 0 for _ in range(2000)) / 2000


def main():
    rng = random.Random(0)
    for name in sys.argv[1:]:
        L = lambda p: {json.loads(l)["id"]: json.loads(l) for l in open(p, encoding="utf-8")}
        base, force = L(f"runs/results/{name}/chainrag.jsonl"), L(f"runs/results/{name}/force_answer.jsonl")
        import os
        p = f"runs/results_distilled/{name}/specpath_nofallback.jsonl"
        dr = L(p if os.path.exists(p) else f"runs/results_distilled/{name}/specpath.jsonl")  # same logged drafts
        ids = sorted(set(base) & set(dr) & set(force))
        best_draft = lambda i: max([x for x in dr[i]["drafts"] if not is_ab(x["answer"])] or [{"answer": "", "p_yes": 0}],
                                   key=lambda x: x["p_yes"])["answer"]
        res = {"force": [], "cascade": [], "force+draft": []}
        for i in ids:
            g, b, f = base[i]["gold"], base[i]["pred"], force[i]["pred"]
            cas = best_draft(i) if is_ab(b) and best_draft(i) else b
            fd = best_draft(i) if is_ab(f) and best_draft(i) else f
            res["force"].append(em(f, g)); res["cascade"].append(em(cas, g)); res["force+draft"].append(em(fd, g))
        n = len(ids)
        out = [f"{m} {100 * sum(v) / n:.1f}" for m, v in res.items()]
        p1 = boot([a - b for a, b in zip(res["cascade"], res["force"])], rng)
        p2 = boot([a - b for a, b in zip(res["force+draft"], res["force"])], rng)
        print(f"{name}: " + " | ".join(out) + f" | p(cascade>force)={p1:.3f} p(force+draft>force)={p2:.3f}")


if __name__ == "__main__":
    main()
