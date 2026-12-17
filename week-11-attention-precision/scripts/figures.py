"""Figures for week 11. Usage: python3 scripts/figures.py (run from the week directory)."""
import re
from math import comb, log2, sqrt
import matplotlib
import matplotlib.ticker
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
fig.tight_layout(); fig.savefig("figures/fig2-exponent.svg"); plt.close(fig)

import json
fig, ax = plt.subplots(figsize=(7.2, 4.8))
base = json.load(open("results/qwen3-b16.json"))["ppl_plain"]
ax.axhspan(base, base * 1.01, color=GREEN, alpha=0.15, lw=0)
for bits, c, lab in ((16, SLATE, "bf16"), (8, BLUE, "int8"), (6, GREEN, "int6"), (4, ORANGE, "int4")):
    d = json.load(open(f"results/qwen3-b{bits}.json"))["ppl"]
    r = sorted(int(k) for k in d)
    ax.plot(r, [d[str(k)] for k in r], "o-", color=c, lw=2, ms=5, label=lab)
ax.set_xlabel("features per head (of 128)"); ax.set_ylabel("perplexity, WikiText-2")
ax.set_yscale("log"); ax.set_xlim(28, 132); ax.invert_xaxis()
ax.set_yticks([11, 12, 14, 17, 22, 30]); ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter()); ax.get_yaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.legend(frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4)
fig.tight_layout(); fig.savefig("figures/fig1-qwen3.svg"); plt.close(fig)
print("ok")
