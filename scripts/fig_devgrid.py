"""Gate-setting heatmap: development EM for every gate setting (k,j) and reader (3 dev sets pooled, 900 questions,
standard drafter; abstaining reader takes the MC-CoT pick). Cell colour = EM gain over Abstain2Draft; text = EM.
Numbers are the dev-set gate_explore results (runs/gate_explore_*.txt), as in the paper.
Usage: python -m scripts.fig_devgrid  ->  paper/fig_devgrid.pdf / .png"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

COLS = ["A2D", "(1,0)", "(1,1)", "(1,2)", "(2,0)", "(2,1)", "(2,2)", "(3,0)", "(3,1)", "(3,2)"]
ROWS = {
    "Mistral-7B": [31.9, 37.3, 36.2, 36.0, 35.2, 34.7, 34.8, 33.7, 33.3, 33.3],
    "OLMo-3-7B": [38.9, 41.7, 41.7, 41.6, 40.9, 41.2, 41.2, 40.8, 40.9, 40.9],
    "Falcon3-7B": [40.6, 43.3, 43.0, 42.1, 42.4, 42.3, 41.8, 42.1, 42.2, 42.2],
    "Qwen2.5-7B": [42.0, 42.8, 42.9, 42.7, 43.1, 43.1, 43.2, 43.0, 43.0, 43.0],
    "Granite-4.2-8B$^\\dagger$": [46.7, 48.6, 48.6, 48.4, 47.3, 47.7, 47.7, 46.9, 47.3, 47.3],
    "Qwen2.5-14B": [47.6, 48.7, 47.9, 47.6, 48.9, 48.6, 48.3, 48.3, 48.1, 48.1],
    "Qwen3-8B$^\\ddagger$": [45.3, 46.3, 47.1, 46.3, 46.1, 46.4, 46.1, 45.7, 46.0, 46.0],
}
INK, MUTED, ACCENT = "#1f2328", "#6e7781", "#d9730d"
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"],
                     "mathtext.fontset": "stix"})
cmap = LinearSegmentedColormap.from_list("seqblue", ["#f4f8fd", "#c6dbf3", "#7fb0e6", "#2a6fdb"])

names = list(ROWS)
em = np.array([ROWS[n] for n in names])
gain = em - em[:, :1]
gain[:, 0] = np.nan  # A2D column is the reference, left uncoloured
ypos = [0, 1, 2, 3, 4, 5, 6.25]  # small gap before the held-out reader

fig, ax = plt.subplots(figsize=(3.5, 2.35))
for r, y in enumerate(ypos):
    best = np.nanmax(em[r, 1:])
    for c in range(len(COLS)):
        g = gain[r, c]
        face = "#ffffff" if np.isnan(g) else cmap(min(max(g, 0), 5.0) / 5.0)
        ax.add_patch(Rectangle((c, y), 1, 1, facecolor=face, edgecolor="white", lw=1.0))
        is_best = c > 0 and em[r, c] == best
        txt_col = "white" if (not np.isnan(g) and g > 3.2) else INK
        ax.text(c + 0.5, y + 0.52, f"{em[r, c]:.1f}", ha="center", va="center", fontsize=7.1, color=txt_col,
                fontweight="bold" if is_best else "normal")
# outline the frozen rule (1,0)
ax.add_patch(Rectangle((1, 0), 1, ypos[-1] + 1, fill=False, edgecolor=ACCENT, lw=1.4))
ax.set_xlim(0, len(COLS))
ax.set_ylim(ypos[-1] + 1, 0)
ax.set_xticks([c + 0.5 for c in range(len(COLS))])
ax.set_xticklabels(COLS, fontsize=7.3, color=INK)
ax.xaxis.tick_top()
ax.set_yticks([y + 0.5 for y in ypos])
ax.set_yticklabels(names, fontsize=7.6, color=INK)
ax.tick_params(length=0, pad=2)
for s in ax.spines.values():
    s.set_visible(False)
ax.text(1.5, ypos[-1] + 1.45, "frozen rule", ha="center", va="top", fontsize=7.1, color=ACCENT)
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 5))
cb = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02, ticks=[0, 1, 2, 3, 4, 5])
cb.ax.tick_params(labelsize=6, colors=MUTED, length=2)
cb.outline.set_visible(False)
cb.set_label("EM gain over A2D (pts)", fontsize=7.1, color=INK)
fig.tight_layout(pad=0.3)
for ext in ("pdf", "png"):
    fig.savefig(f"paper/fig_devgrid.{ext}", dpi=300)
print("wrote paper/fig_devgrid.pdf/.png")
