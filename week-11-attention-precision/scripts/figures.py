"""Figures for week 11. Usage: python3 scripts/figures.py (run from the week directory)."""
import re
from math import comb, log2, sqrt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, ORANGE, BLUE, GREEN, SLATE, PURPLE = "#263440", "#bb6548", "#2d6090", "#4a8472", "#5a6871", "#7a5c99"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": SLATE, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "svg.fonttype": "none"})


def H(x):
    return 0.0 if x <= 0 or x >= 1 else -x * log2(x) - (1 - x) * log2(1 - x)


def phi(k, g):
    return max(sqrt(m) * H(min(g / m, 0.5)) for m in range(1, k + 1))


g = np.linspace(0, 2.4, 1200)
fig, ax = plt.subplots(figsize=(7.2, 5.0))
for k, c in zip((1, 2, 3, 4), (SLATE, BLUE, ORANGE, GREEN)):
    ax.plot(g, [phi(k, x) for x in g], color=c, lw=2.2, label=f"{k} field{'s' if k > 1 else ''}, swaps allowed")
ax.plot(g, [3 * H(min(x / 3, 0.5)) for x in g], color=ORANGE, lw=1.6, ls="--", label="3 fields, one split only")
for x in (0.3318096716, 0.5856937633):
    ax.plot([x], [phi(3, x)], "o", color=ORANGE, ms=6)
ax.set_xlabel("precision kept, q / n")
ax.set_ylabel("log₂(features) / n")
ax.set_xlim(0, 2.4); ax.set_ylim(0, 3.1)
ax.legend(frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
fig.tight_layout(); fig.savefig("figures/fig1-exponent.svg"); plt.close(fig)

rows = {}
for line in open("results/k2n3.txt"):
    m = re.search(r"q=(\d) method=(\w+).*total=(\d+)", line)
    if m:
        rows[(int(m.group(1)), m.group(2))] = int(m.group(3))
qs = sorted({q for q, _ in rows})
fig, ax = plt.subplots(figsize=(7.2, 4.8))
ax.plot(qs, [rows[(q, "ordinary")] for q in qs], "o-", color=SLATE, lw=2, label="one split (exact minimum)")
EXACT = int(open("results/exact26.txt").read().split("total width:")[1])
ax.plot(qs, [min(rows[(q, "best")], EXACT) for q in qs], "o-", color=BLUE, lw=2, label=f"with swaps (capped by the {EXACT}-feature exact model)")
ax.plot(qs, [sum(comb(3, j) for j in range(q)) for q in qs], "o--", color=GREEN, lw=1.6, label="lower bound for any model")
ax.plot([2], [4], "*", color=ORANGE, ms=15, label="the swap trick at q = 2 (optimal)")
ax.axhline(64, color=SLATE, lw=0.8, ls=":"); ax.text(7.0, 61.5, "64", va="top", ha="center", color=SLATE, fontsize=10)
ax.set_xlabel("bits kept, q"); ax.set_ylabel("features")
ax.set_xticks(qs); ax.set_ylim(0, 70)
ax.legend(frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
fig.tight_layout(); fig.savefig("figures/fig2-counts.svg"); plt.close(fig)
print("ok")
