"""Test-only evaluation of the frozen global rule for one results root (no dev sets needed).
Usage: python -m scripts.dense_eval <RES root, e.g. runs/r2/dense/results>"""
import sys

from scripts import gate_explore as G
from specpath.metrics import em

G.RES = sys.argv[1].rstrip("/")
P = lambda v: 100 * sum(v) / len(v)
for n in G.TEST:
    rows = G.load(n, "")
    rd = [em(c["reader"], c["gold"]) for c, _, _ in rows]
    fo = [em(f["pred"], c["gold"]) for c, f, _ in rows]
    a = [em(G.a2d(c, f, d), c["gold"]) for c, f, d in rows]
    g = [em(G.rule(c, f, d, *G.FIXED_RULE), c["gold"]) for c, f, d in rows]
    print(f"{n}: reader {P(rd):.1f} | force {P(fo):.1f} | A2D {P(a):.1f} | BSD {P(g):.1f} "
          f"d={P(g) - P(a):+.1f} p(>A2D)={G.boot([x - y for x, y in zip(g, a)]):.3f}")
