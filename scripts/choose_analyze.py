"""Where does MC-CoT selection win/lose vs the reader? Plus gated rules."""
import json
import sys

from specpath.metrics import em, normalize

AB = {"unknown", "none", "not provided", "not mentioned", "n/a", "no information", ""}


def is_ab(p):
    return normalize(p) in AB or "not " in p.lower()[:12]


for name in sys.argv[1:]:
    R = [json.loads(l) for l in open(f"runs/results/{name}/choose.jsonl", encoding="utf-8")]
    n = len(R)
    win = lose = 0
    rules = {"reader": 0, "cot": 0, "cot_if_ab": 0, "cot_if_ab_or_2drafts": 0, "cot_if_ab_or_3drafts": 0,
             "cot_if_ab_or_draftmaj": 0}
    srcstat = {}
    for r in R:
        g, rd = r["gold"], r["reader"]
        cs = r["cands"]
        ch = next((c for c in cs if c.get("mc_cot") == 1.0), None)
        cot = ch["answer"] if ch else (rd if not is_ab(rd) or not cs else cs[0]["answer"])
        e_r, e_c = em(rd, g), em(cot, g)
        win += e_c > e_r; lose += e_c < e_r
        rules["reader"] += e_r; rules["cot"] += e_c
        ab = is_ab(rd)
        nd = sum(s == "draft" for s in ch["src"]) if ch else 0
        rules["cot_if_ab"] += e_c if ab else e_r
        rules["cot_if_ab_or_2drafts"] += e_c if (ab or nd >= 2) else e_r
        rules["cot_if_ab_or_3drafts"] += e_c if (ab or nd >= 3) else e_r
        # drafts majority answer differs from reader and cot agrees with it
        dcount = {}
        for c in cs:
            dcount[c["key"]] = sum(s == "draft" for s in c["src"])
        maj = max(dcount, key=dcount.get) if dcount else None
        rules["cot_if_ab_or_draftmaj"] += e_c if (ab or (ch and ch["key"] == maj and dcount[maj] >= 2)) else e_r
        if ch:
            k = "+".join(sorted(set(ch["src"])))
            s = srcstat.setdefault(k, [0, 0]); s[0] += 1; s[1] += em(ch["answer"], g)
    print(f"{name}: cot wins {win} loses {lose}")
    print("   " + " | ".join(f"{k} {100 * v / n:.1f}" for k, v in rules.items()))
    print("   chosen-candidate source -> (count, correct):", srcstat)
