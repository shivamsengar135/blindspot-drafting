"""Gain decomposition: for each reader, the non-abstaining answers the frozen gate overrides, split into fixed
(wrong -> right), still wrong (wrong -> other wrong) and broke (right -> wrong); right-hand labels give override
precision = fixed / (fixed + broke) and the EM gain (pts, all questions) from overrides. Test sets pooled, standard
drafter. Numbers from runs/error_stats / gate_explore outputs, as in the paper.
Usage: python -m scripts.fig_decomp  ->  paper/fig_decomp.pdf / .png"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# reader: (overrides n, fixed, broke, override EM gain)
D = {
    "Mistral-7B": (536, 134, 30, 3.47),
    "OLMo-3-7B": (449, 117, 30, 2.90),
    "Falcon3-7B": (437, 98, 37, 2.03),
    "Qwen2.5-7B": (286, 55, 39, 0.53),
    "Granite-4.2-8B$^\\dagger$": (452, 63, 31, 1.07),
    "Qwen2.5-14B": (370, 60, 52, 0.27),
    "Qwen3-8B$^\\ddagger$": (321, 48, 46, 0.07),
}
INK, MUTED = "#1f2328", "#6e7781"
FIX, SAME, BROKE = "#2a6fdb", "#c9d1d9", "#d9730d"
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"],
                     "mathtext.fontset": "stix"})

names = list(D)
ypos = [0, 1, 2, 3, 4, 5, 6.35]
fig, ax = plt.subplots(figsize=(3.5, 2.3))
H = 0.68
for y, n in zip(ypos, names):
    tot, fx, br, g = D[n]
    same = tot - fx - br
    ax.barh(y, fx, height=H, color=FIX, edgecolor="white", lw=1.0)
    ax.barh(y, same, left=fx, height=H, color=SAME, edgecolor="white", lw=1.0)
    ax.barh(y, br, left=fx + same, height=H, color=BROKE, edgecolor="white", lw=1.0)
    ax.text(fx / 2, y, str(fx), ha="center", va="center", fontsize=6.8, color="white")
    ax.text(fx + same + br / 2, y, str(br), ha="center", va="center", fontsize=6.8, color=INK)
    prec = 100 * fx / (fx + br)
    ax.text(655, y, f"{prec:.0f}%", ha="right", va="center", fontsize=7.3, color=INK)
    ax.text(735, y, f"{g:+.2f}", ha="right", va="center", fontsize=7.3, color=INK)
ax.text(655, -0.85, "prec.", ha="right", va="center", fontsize=7.3, color=MUTED)
ax.text(735, -0.85, "gain", ha="right", va="center", fontsize=7.3, color=MUTED)
ax.set_yticks(ypos)
ax.set_yticklabels(names, fontsize=7.6, color=INK)
ax.set_ylim(ypos[-1] + 0.6, -1.3)
ax.set_xlim(0, 740)
ax.set_xticks([0, 100, 200, 300, 400, 500])
ax.set_xlabel("Overridden non-abstaining answers (of 3,000)", fontsize=7.6, color=INK)
ax.tick_params(axis="x", colors=MUTED, labelsize=6, length=2)
ax.tick_params(axis="y", length=0, pad=2)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(MUTED)
ax.spines["bottom"].set_bounds(0, 500)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (FIX, SAME, BROKE)]
ax.legend(handles, ["fixed (wrong$\\to$right)", "no EM change", "broke (right$\\to$wrong)"], fontsize=6.8,
          ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), handlelength=1.0,
          columnspacing=0.9, handletextpad=0.4)
fig.tight_layout(pad=0.3)
for ext in ("pdf", "png"):
    fig.savefig(f"paper/fig_decomp.{ext}", dpi=300)
print("wrote paper/fig_decomp.pdf/.png")
