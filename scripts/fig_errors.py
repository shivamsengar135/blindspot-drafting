"""Error-analysis chart: 99 hand-labelled wrong answers of the Qwen2.5-7B reader (33 per test set). For each error type,
the number of errors, how many some full-evidence cross-family draft answers exactly right, and how many BSD-Vote fixes.
Numbers from runs/error_stats_vote.txt (scripts/error_stats_vote.py; updated 2026-12-24 from SC-5 + subset drafts).
Usage: python -m scripts.fig_errors  ->  paper/fig_errors.pdf / .png"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# type: (errors, some full-evidence draft right, fixed by BSD-Vote)
D = {
    "Surface / granularity": (26, 12, 6),
    "Wrong bridge entity": (23, 2, 0),
    "Abstention": (22, 4, 3),
    "Comparison / yes-no": (9, 6, 2),
    "Answer type": (9, 6, 3),
    "Wrong date or number": (6, 1, 0),
    "Questionable gold": (3, 0, 0),
    "Malformed output": (1, 1, 1),
}
INK, MUTED = "#1f2328", "#6e7781"
COLS = ("#c9d1d9", "#2a6fdb", "#d9730d")
LABELS = ("errors", "some full-evidence draft right", "fixed by BSD-Vote")
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix"})

fig, ax = plt.subplots(figsize=(3.5, 2.45))
H = 0.26
for r, (name, vals) in enumerate(D.items()):
    for k, v in enumerate(vals):
        ax.barh(r + (k - 1) * H, v, height=H * 0.92, color=COLS[k], edgecolor="white", lw=0.6)
    # one label per run of equal values, so short equal bars (e.g. 1/1/1) do not stack overlapping labels
    k = 0
    while k < len(vals):
        e = k
        while e + 1 < len(vals) and vals[e + 1] == vals[k]:
            e += 1
        ax.text(vals[k] + 0.4, r + ((k + e) / 2 - 1) * H, str(vals[k]), va="center", ha="left", fontsize=6.0, color=INK)
        k = e + 1
ax.set_yticks(range(len(D)))
ax.set_yticklabels(list(D), fontsize=7.6, color=INK)
ax.set_ylim(len(D) - 0.5, -0.9)
ax.set_xlim(0, 29)
ax.set_xticks([0, 5, 10, 15, 20, 25])
ax.set_xlabel("Wrong reader answers (of 99 labelled)", fontsize=7.6, color=INK)
ax.tick_params(axis="x", colors=MUTED, labelsize=6, length=2)
ax.tick_params(axis="y", length=0, pad=2)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(MUTED)
ax.grid(axis="x", color="#e6eaef", lw=0.5)
ax.set_axisbelow(True)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLS]
ax.legend(handles, LABELS, fontsize=6.8, ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.38, 0.985),
          handlelength=1.0, columnspacing=0.6, handletextpad=0.4)
fig.tight_layout(pad=0.3)
for ext in ("pdf", "png"):
    fig.savefig(f"paper/fig_errors.{ext}", dpi=300)
print("wrote paper/fig_errors.pdf/.png")
