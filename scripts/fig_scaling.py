"""Headline figure: mean gain of the global rule over Abstain2Draft vs mean reader EM (3 test sets, n=1000 each).
Numbers are copied from the per-reader gate_explore runs recorded in paper/draft.md.
Usage: python -m scripts.fig_scaling  ->  paper/fig_scaling.pdf / .png"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# reader: (mean reader EM, mean gain over A2D)
PTS = {
    "Mistral-7B": (29.7, 3.4),
    "OLMo-3-7B": (37.2, 2.9),
    "Falcon3-7B": (39.1, 2.1),
    "Qwen2.5-7B": (40.8, 0.5),  # standard drafter, as for every other reader
    "Granite-4.2-8B": (46.3, 1.1),  # 1024-token reader budget (job 65)
    "Qwen2.5-14B": (47.3, 0.2),
}
INK, MUTED, MARK = "#1f2328", "#6e7781", "#2a6fdb"

fig, ax = plt.subplots(figsize=(4.6, 3.2))
xs = [v[0] for v in PTS.values()]
ys = [v[1] for v in PTS.values()]
ax.scatter(xs, ys, s=46, color=MARK, edgecolor="white", linewidth=1.5, zorder=2)
off = {"Qwen2.5-7B": (-62, -14), "Qwen2.5-14B": (-24, 8), "Granite-4.2-8B": (-50, 8), "Falcon3-7B": (6, 4),
       "OLMo-3-7B": (6, 4)}
for name, (x, y) in PTS.items():
    ax.annotate(name, (x, y), xytext=off.get(name, (6, 4)), textcoords="offset points", fontsize=8, color=INK)
# held-out seventh reader (job 70, run after all choices were fixed): reader 52.6/26.5/55.9, gain -0.5/+1.0/-0.1
HX, HY = (52.6 + 26.5 + 55.9) / 3, (-0.5 + 1.0 - 0.1) / 3
ax.scatter([HX], [HY], s=46, facecolor="white", edgecolor=MARK, linewidth=1.5, zorder=3)
ax.annotate("Qwen3-8B (held out)", (HX, HY), xytext=(-48, -16), textcoords="offset points", fontsize=8, color=INK)
ax.axhline(0, color=MUTED, lw=0.8, ls=":")
ax.set_xlabel("Mean reader EM (%)", color=INK)
ax.set_ylabel("Mean EM gain over Abstain2Draft (pts)", color=INK)
ax.set_xlim(26, 50)
ax.set_ylim(-0.5, 4)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(MUTED)
ax.tick_params(colors=MUTED, labelsize=8)
ax.grid(axis="y", color="#d0d7de", lw=0.5)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"paper/fig_scaling.{ext}", dpi=200)
print("wrote paper/fig_scaling.pdf/.png")
