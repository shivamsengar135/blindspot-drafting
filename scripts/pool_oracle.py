"""Offline estimate for the pooled drafter (standard + cross-family drafts, 8 per question): rescue / echo on
non-abstaining reader errors and the candidate oracle, per reader, on the test sets. No GPU.
Usage: python -m scripts.pool_oracle"""
from scripts import gate_explore as G
from specpath.metrics import em, normalize

READERS = {"Mistral-7B": "runs/r2/results", "OLMo-3-7B": "runs/rd_olmo3_7b/results",
           "Falcon3-7B": "runs/rd_falcon3_7b/results", "Qwen2.5-7B": "runs/results",
           "Granite-4.2-8B": "runs/rd_granite42_8b_long/results", "Qwen2.5-14B": "runs/rd_qwen25_14b/results"}

print(f"{'reader':15s} {'errors':>6s} | rescue std / xfam / pool | echo std / xfam / pool | oracle std / xfam / pool")
for name, res in READERS.items():
    G.RES = res
    err = 0
    resc = {"std": 0, "xfam": 0, "pool": 0}
    echo = dict(resc)
    orc = dict(resc)
    n = 0
    for ds in G.TEST:
        std = {c["id"]: d for c, _, d in G.load(ds, "")}
        for c, _, dx in G.load(ds, "_xfam"):
            sets = {"std": [d["answer"] for d in std[c["id"]]], "xfam": [d["answer"] for d in dx]}
            sets["pool"] = sets["std"] + sets["xfam"]
            r, g = c["reader"], c["gold"]
            n += 1
            for k, ans in sets.items():
                orc[k] += em(r, g) or any(em(a, g) for a in ans)
            if G.is_ab(r) or em(r, g):
                continue
            err += 1
            for k, ans in sets.items():
                resc[k] += any(em(a, g) for a in ans)
                echo[k] += any(normalize(a) == normalize(r) for a in ans)
    f = lambda d, m: " / ".join(f"{100 * d[k] / m:.1f}" for k in ("std", "xfam", "pool"))
    print(f"{name:15s} {err:6d} | {f(resc, err)} | {f(echo, err)} | {f(orc, n)}")
