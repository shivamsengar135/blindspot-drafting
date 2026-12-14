"""Accuracy vs cost figure (2026-12-07): test EM against extra reader-equivalent tokens per question for
self-consistency SC-5/9/13/17 (greedy + first k-1 samples of the 16-sample run) and, since 2026-12-09, the
SC-5 + full-evidence drafts vote that development data adopted (scripts/fullev_gated.py; earlier versions plotted
the token-matched subset-draft vote).
Tokens: prompt counted once per request + generated tokens; 3B drafter tokens weighted by 3/7 (7B readers) or
3/14 (14B reader). Usage: python -m scripts.fig_cost -> paper/fig_cost.pdf/.png"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scripts import gate_explore as G  # noqa: E402
from scripts.controls_offline import ROOTS, jl, load, vote  # noqa: E402
from scripts import fullev_extra as FX  # noqa: E402
from scripts.hybrid_explore import hybrid, scm  # noqa: E402
from specpath.metrics import em  # noqa: E402

READERS = [("Qwen2.5-7B", 3 / 7, "#2a78d6"), ("Mistral-7B", 3 / 7, "#eb6834"), ("Qwen2.5-14B", 3 / 14, "#1baf7a")]
NAMES = {"2wiki_1000": "2Wiki", "musique_1000": "MuSiQue", "hotpotqa_1000": "HotpotQA"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d0d7de"
P = lambda v: 100 * sum(v) / len(v)

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
rows = []
for ax, n in zip(axes, G.TEST):
    for r, wt, col in READERS:
        x, s4 = load(r, n)
        s16 = jl(f"{ROOTS[r]}/results_self16/{n}/specpath_nofallback.jsonl")
        ids = [i for i in x if i in s4 and i in s16]
        gold = [x[i][0]["gold"] for i in ids]
        S = json.load(open(f"{ROOTS[r]}/results_self16/{n}/summary.json"))
        xf = json.load(open(f"{ROOTS[r]}/results_xfam/{n}/summary.json"))["results"]["specpath_nofallback"]
        tok = {k: (S["prompt_tokens_per_q"] + S["gen_tokens_per_q"] / 16 * (k - 1)) / 1000 for k in (5, 9, 13, 17)}
        sc = {k: P([em(scm(*x[i], s16[i], k - 1), g) for i, g in zip(ids, gold)]) for k in (5, 9, 13, 17)}
        # stars: SC-5 + full-evidence drafts (adopted on dev, weights 1/1/0/1.5; scripts/fullev_gated.py)
        _, fe, _, _, _ = FX.load(r, n)
        hy = P([em(hybrid(*fe[i], s4[i], *FX.W), g) for i, g in zip(ids, gold)])
        F = json.load(open(f"{ROOTS[r]}/results_fullev/{n}/summary.json"))
        htok = tok[5] + (F["prompt_tokens_per_q"] + F["gen_tokens_per_q"]) * wt / 1000
        ax.plot(list(tok.values()), list(sc.values()), color=col, lw=2, marker="o", ms=4.5, mec="white", mew=1, zorder=2)
        ax.scatter([htok], [hy], marker="*", s=110, color=col, edgecolor="white", linewidth=1, zorder=3)
        rows.append((NAMES[n], r, *[round(sc[k], 1) for k in (5, 9, 13, 17)], round(hy, 1),
                     *[round(tok[k], 2) for k in (5, 17)], round(htok, 2)))
    ax.set_title(NAMES[n], fontsize=9, color=INK)
    ax.set_xlabel("Extra tokens / question (k)", fontsize=8, color=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=7)
    ax.grid(axis="y", color=GRID, lw=0.5)
axes[0].set_ylabel("Test EM (%)", fontsize=8, color=INK)
handles = [plt.Line2D([], [], color=c, lw=2, marker="o", ms=4.5, mec="white", label=r) for r, _, c in READERS]
handles += [plt.Line2D([], [], color=MUTED, lw=0, marker="o", ms=4.5, label="SC-5/9/13/17"),
            plt.Line2D([], [], color=MUTED, lw=0, marker="*", ms=9, label="SC-5 + full-ev. drafts")]
fig.legend(handles=handles, loc="upper center", ncol=5, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.9))
for ext in ("pdf", "png"):
    fig.savefig(f"paper/fig_cost.{ext}", dpi=200)
for r in rows:
    print(r)
print("wrote paper/fig_cost.pdf/.png")
