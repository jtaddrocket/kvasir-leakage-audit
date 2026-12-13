"""Fig. 1 (audit pipeline) and Fig. 3 (cross-dataset label agreement; counts from analysis/01_audit_stats.py)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import *  # noqa: E402,F401,F403
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import os

OUT = str(FIGS)
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "axes.labelcolor": "#222222",
                     "xtick.color": "#444444", "ytick.color": "#444444"})
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2 = "#222222", "#666666"

# ---------- Fig 1: audit pipeline schematic ----------
fig, ax = plt.subplots(figsize=(7.0, 2.2), dpi=300)
ax.set_xlim(0, 100); ax.set_ylim(0, 34); ax.axis("off")
stages = [
    ("Stage 1", "Index and\nmap labels", "7,999 + 10,662 images;\nHyperKvasir classes\nmapped to 8 (HK8)"),
    ("Stage 2", "Central-crop\nhashing", "64-bit pHash on the\ncentral 75%; borders\nand overlay excluded"),
    ("Stage 3", "Embedding\nsimilarity", "Frozen DINOv2\nViT-S/14; cosine of\nclass tokens"),
    ("Stage 4", "Duplicate\ngraph", "(h \u2264 10 and s \u2265 0.90)\nor s \u2265 0.97; connected\ncomponents = groups"),
    ("Stage 5", "Group-aware\nevaluation", "Random vs grouped\nsplits; HK8 leaky vs\nstrict; label audit"),
]
w, gap, x0 = 18.0, 2.0, 1.0
for i, (tag, name, desc) in enumerate(stages):
    x = x0 + i * (w + gap)
    ax.add_patch(FancyBboxPatch((x, 1.5), w, 28.5, boxstyle="round,pad=0.2,rounding_size=1.2",
                                fc="#eef4fc", ec=BLUE, lw=0.8))
    ax.text(x + w / 2, 27.6, tag, ha="center", va="center", fontsize=7, color=BLUE, weight="bold")
    ax.text(x + w / 2, 21.8, name, ha="center", va="center", fontsize=7.5, color=INK, weight="bold")
    ax.text(x + w / 2, 9.0, desc, ha="center", va="center", fontsize=5.5, color=INK2)
    if i < len(stages) - 1:
        ax.annotate("", xy=(x + w + gap - 0.3, 21.5), xytext=(x + w + 0.3, 21.5),
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8))
ax.text(50, 33, "Input: Kvasir-v2 (8 classes)  +  HyperKvasir labelled set (23 classes), pooled into one graph of 18,661 images",
        ha="center", va="center", fontsize=7, color=INK)
fig.savefig(f"{OUT}/fig1_pipeline.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------- Fig 2: cross-dataset label agreement on 1-1 near-duplicate pairs ----------
rows = [  # (Kvasir-v2 class, n, same label, other label, Barrett's)
    ("Esophagitis", 619, 498, 52, 69),
    ("Normal Z-line", 654, 627, 23, 4),
    ("Normal pylorus", 744, 744, 0, 0),
    ("Normal cecum", 399, 397, 2, 0),
    ("Dyed-lifted polyps", 333, 329, 4, 0),
    ("Dyed resection margins", 307, 302, 5, 0),
    ("Polyps", 138, 138, 0, 0),
    ("Ulcerative colitis", 221, 213, 8, 0),
]
fig, ax = plt.subplots(figsize=(3.45, 2.7), dpi=300)
ys = list(range(len(rows)))[::-1]
for y, (name, n, s, o, b) in zip(ys, rows):
    ps, po, pb = 100 * s / n, 100 * o / n, 100 * b / n
    ax.barh(y, ps, color=BLUE, height=0.62, edgecolor="white", lw=0.8)
    if po > 0:
        ax.barh(y, po, left=ps, color=ORANGE, height=0.62, edgecolor="white", lw=0.8)
    if pb > 0:
        ax.barh(y, pb, left=ps + po, color=AQUA, height=0.62, edgecolor="white", lw=0.8)
    ax.text(101, y, f"{ps:.1f}%  (n = {n})", va="center", fontsize=6.3, color=INK)
ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows], fontsize=6.8)
ax.set_xlim(70, 100); ax.set_xticks([70, 80, 90, 100])
ax.set_xlabel("Share of one-to-one pairs (%)", fontsize=7)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE, label="Same label in HyperKvasir"),
                   Patch(color=ORANGE, label="Other label"),
                   Patch(color=AQUA, label="Barrett's / short-segment")],
          loc="upper center", bbox_to_anchor=(0.40, 1.18), ncol=2, frameon=False, fontsize=6.0,
          handlelength=1.0, columnspacing=0.8)
fig.savefig(f"{OUT}/fig2_label_agreement.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

