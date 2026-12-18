"""Figures for the final report that are not in the Milestone 2 report (same style as figs.py).
All values are read from results/final/ (the executed final evaluation and dev comparisons)."""
import json, os, shutil, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

SP = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("BAYAN_REPO", "/home/claude/bayan-arabic-pdf-qa")
RES = f"{REPO}/results/final"
OUT = f"{SP}/fig/"
os.makedirs(OUT, exist_ok=True)
BLUE, GREEN, GOLD, PURPLE, RED = "#1f5fad", "#2a9d7f", "#c98a1c", "#9b5fc0", "#c4504a"
INK, MUTED, GRID, LIGHT = "#1d2330", "#5d6675", "#e4e7ec", "#b9c9dd"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.grid": True, "axes.grid.axis": "x", "grid.color": GRID,
                     "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200,
                     "text.color": INK})


def hbars(ax, df, cols, colors, labels=None, xmax=1.0, fmt="{:.2f}"):
    n, m = len(df), len(cols); h = 0.8 / m
    y = np.arange(n)
    for j, (c, col) in enumerate(zip(cols, colors)):
        ys = y - 0.4 + h * (j + 0.5)
        ax.barh(ys, df[c].values, height=h * 0.86, color=col, label=c)
        for yy, v in zip(ys, df[c].values):
            ax.text(v + xmax * 0.01, yy, fmt.format(v), va="center", fontsize=7.3, color=INK)
    ax.set_yticks(y, labels or df.index); ax.invert_yaxis(); ax.set_xlim(0, xmax)
    ax.tick_params(axis="y", length=0)


# Milestone 1 EDA figures (as submitted)
for src, dst in [("m1img/p-000.png", "m1_eda1.png"), ("m1img/p-001.png", "m1_eda2.png"), ("m1img/p-004.png", "m1_eda3.png")]:
    if os.path.exists(f"{SP}/{src}"):
        shutil.copy(f"{SP}/{src}", OUT + dst)

# Fig: answer-model comparison on dev
MC = pd.read_csv(f"{RES}/model_comparison_dev.csv", index_col=0)
fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.6))
hbars(axes[0], MC, ["answer recall (num)", "citation accuracy"], [BLUE, GOLD])
axes[0].set_title("Answer quality (dev, 69 answerable)", fontsize=8.6, color=INK, loc="left")
axes[0].legend(["answer recall", "citation accuracy"], ncol=2, loc="lower center", bbox_to_anchor=(0.45, -0.36), fontsize=7.5)
MC2 = MC.rename(columns={"abstention F1": "abstention F1", "false abstention": "false-abstention rate"})
hbars(axes[1], MC2, ["abstention F1", "false-abstention rate"], [PURPLE, RED])
axes[1].set_yticklabels([]); axes[1].set_title("Abstention (dev, all 90)", fontsize=8.6, color=INK, loc="left")
axes[1].legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.36), fontsize=7.5)
fig.tight_layout(); fig.savefig(OUT + "fig6_models_dev.png"); plt.close(fig)

# Fig: before / after on the test set
BA = pd.read_csv(f"{RES}/before_after_test.csv", index_col=0)
lab = ["Milestone 2 · Qwen2.5-3B · prompt v1", "Final · Qwen2.5-3B · v2.1", "Final · Qwen2.5-7B · v2.1",
       "Final · Qwen3.5-4B · v2.1 (final system)"]
fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8), gridspec_kw={"width_ratios": [1.55, 1]})
hbars(axes[0], BA, ["F1 (numeral-aware)", "recall (numeral-aware)", "citation accuracy"], [BLUE, GREEN, GOLD], lab)
axes[0].set_title("Answer quality (161 answerable test questions)", fontsize=8.6, color=INK, loc="left")
axes[0].legend(["F1", "answer recall", "citation accuracy"], ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.34), fontsize=7.5)
cols = ["citation-only / empty", "Chinese/CJK", "mostly English"]
left = np.zeros(len(BA))
for c, col in zip(cols, [GOLD, RED, "#9a9a9a"]):
    axes[1].barh(range(len(BA)), BA[c].values, left=left, color=col, height=0.6, label=c)
    left += BA[c].values
for i, v in enumerate(left):
    axes[1].text(v + 0.4, i, f"{int(v)}", va="center", fontsize=7.5)
axes[1].set_yticks(range(len(BA)), [""] * len(BA)); axes[1].invert_yaxis(); axes[1].tick_params(axis="y", length=0)
axes[1].set_title("Problem outputs (of 210)", fontsize=8.6, color=INK, loc="left"); axes[1].set_xlim(0, max(left) * 1.18)
axes[1].legend(["citation-only", "Chinese", "English"], ncol=1, loc="lower right", fontsize=7.3)
fig.tight_layout(); fig.savefig(OUT + "fig7_final.png"); plt.close(fig)

# Fig: Milestone 2 failures resolved by the final system
FC = pd.read_csv(f"{RES}/m2_failures_by_category.csv")
FC = FC[FC.category != "all"].iloc[::-1]
short = {"A": "A · Citation-only / empty", "B": "B · Language drift", "C": "C · Retrieval miss",
         "D": "D · Wrong evidence", "E": "E · Incomplete list / multi-part", "F": "F · Off-target / unsupported",
         "G": "G · Correct, penalised by metric", "H": "H · False abstention", "I": "I · Answered unanswerable"}
fixed_col = [c for c in FC.columns if c.startswith("fixed (Qwen3.5")][0]
fig, ax = plt.subplots(figsize=(7.2, 2.9))
y = np.arange(len(FC))
ax.barh(y, FC.n, color=LIGHT, height=0.7, label="Milestone 2 failures")
ax.barh(y, FC[fixed_col], color=BLUE, height=0.7, label="resolved by the final system")
for i, (n, f) in enumerate(zip(FC.n, FC[fixed_col])):
    ax.text(n + 0.3, i, f"{int(f)} / {int(n)}", va="center", fontsize=7.8)
ax.set_yticks(y, [short[c] for c in FC.category]); ax.tick_params(axis="y", length=0)
ax.legend(loc="lower right", fontsize=8); ax.set_xlabel("test questions (99 Milestone 2 failures)")
fig.tight_layout(); fig.savefig(OUT + "fig8_recheck.png"); plt.close(fig)
print("figures:", sorted(os.listdir(OUT)))
