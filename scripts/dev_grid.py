"""Supplement Table: development-set EM (3 dev sets pooled, 900 questions) of A2D and of the gate (k, j) grid,
standard drafter, ab_mode='cot', per reader. Marks the frozen global rule (1,0). Prints LaTeX rows.
Usage: python -m scripts.dev_grid > runs/dev_grid.tex"""
from scripts import gate_explore as G
from specpath.metrics import em

READERS = {"Mistral-7B": "runs/r2/results", "OLMo-3-7B": "runs/rd_olmo3_7b/results",
           "Falcon3-7B": "runs/rd_falcon3_7b/results", "Qwen2.5-7B": "runs/results",
           "Granite-4.2-8B$^\\dagger$": "runs/rd_granite42_8b_long/results", "Qwen2.5-14B": "runs/rd_qwen25_14b/results"}
GRID = [(k, j) for k in (1, 2, 3) for j in (0, 1, 2)]
for name, res in READERS.items():
    G.RES = res
    data = [x for ds in G.DEV for x in G.load(ds, "")]
    n = len(data)
    a2d = 100 * sum(em(G.a2d(c, f, d), c["gold"]) for c, f, d in data) / n
    vals = [100 * sum(em(G.rule(c, f, d, k, j, "cot"), c["gold"]) for c, f, d in data) / n for k, j in GRID]
    best = max(vals)
    cells = [(f"\\textbf{{{v:.1f}}}" if abs(v - best) < 1e-9 else f"{v:.1f}") for v in vals]
    print(f"{name} & {a2d:.1f} & " + " & ".join(cells) + r" \\")
