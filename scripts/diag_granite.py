"""Diagnose a reader's std vs xfam gap under the global rule.
Per test set and drafter: broken reader outputs (raw JSON/reasoning instead of a short answer), how many questions
got an MC-CoT choice, how often the rule overrides the reader, and how many overrides fix / break an answer.
Usage: python -m scripts.diag_granite [results_root]"""
import sys

from scripts import gate_explore as G
from specpath.metrics import em


def broken(p):
    return '"reasoning"' in p or len(p) > 200


G.RES = sys.argv[1] if len(sys.argv) > 1 else "runs/rd_granite42_8b/results"
for ds in G.TEST:
    for tag in ("", "_xfam"):
        rows = G.load(ds, tag)
        nb = sum(broken(c["reader"]) for c, _, _ in rows)
        nchoice = sum(any(x.get("mc_cot") == 1.0 for x in c["cands"]) for c, _, _ in rows)
        ov = fix = brk = ov_b = fix_b = 0
        for c, f, d in rows:
            out = G.rule(c, f, d, *G.FIXED_RULE)
            if out != c["reader"]:
                ov += 1
                g, r = em(out, c["gold"]), em(c["reader"], c["gold"])
                fix += g and not r
                brk += r and not g
                if broken(c["reader"]):
                    ov_b += 1
                    fix_b += g
        print(f"{ds} {tag or '_std':6s} broken-reader={nb} with-choice={nchoice} overrides={ov} fixed={fix} "
              f"broke={brk} | overrides-of-broken={ov_b} of-which-correct={fix_b}")
