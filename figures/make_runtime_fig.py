#!/usr/bin/env python3
"""Runtime comparison figure for the appendix (aaai/FIG/runtime.pdf).

Wall-clock measured on one NVIDIA A30, both models on the same
interpreter and GPU:
  EpiSig  SigSIRS head            = 129 s   (pooled, 10 regions, 5 seeds)
  EpiSig  SigLogODE head          =  18 s   (pooled, 10 regions, 5 seeds)
  EpiSig  full benchmark          = 147 s   (both heads, 10 regions, 5 seeds)
  EpiNode one region, one seed    = 446 s   (250 epochs, released code; mean of 3)
  EpiNode full benchmark          = 446*10*5 = 22300 s  (10 regions x 5 seeds)
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = Path("aaai/FIG")
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 17, "font.family": "DejaVu Sans",
    "axes.titlesize": 19, "axes.titleweight": "bold",
    "axes.labelsize": 17, "axes.labelweight": "bold",
    "axes.edgecolor": "#333333", "axes.linewidth": 1.5,
    "axes.grid": True, "grid.color": "#cccccc", "grid.linewidth": 0.9, "grid.alpha": 0.6,
    "xtick.labelsize": 15, "ytick.labelsize": 15,
    "figure.dpi": 150, "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

C_OURS = "#1b3a6b"      # deep blue (EpiSig, full)
C_OURS2 = "#3d6fb4"     # lighter blue (EpiSig heads)
C_EPI = "#c0392b"       # crimson (EpiNode, full)
C_EPI2 = "#e08a80"      # light crimson (EpiNode per unit)

# bottom-to-top so the two full-benchmark bars sit adjacent in the middle
rows = [
    ("EpiNode, full benchmark\n(10 regions $\\times$ 5 seeds)", 22300, C_EPI,  "22,300 s  (6.2 h)"),
    ("EpiNode, one region, one seed",                            446,  C_EPI2, "446 s  (7.4 min)"),
    ("EpiSig, full benchmark\n(both heads, 10 reg. $\\times$ 5 seeds)", 147, C_OURS, "147 s  (2.5 min)"),
    ("EpiSig, SigSIRS head",                                     129,  C_OURS2, "129 s"),
    ("EpiSig, SigLogODE head",                                   18,   C_OURS2, "18 s"),
]
labels = [r[0] for r in rows]
vals = [r[1] for r in rows]
colors = [r[2] for r in rows]
tags = [r[3] for r in rows]
y = list(range(len(rows)))

fig, ax = plt.subplots(figsize=(9.0, 4.7), constrained_layout=True)
ax.barh(y, vals, height=0.66, color=colors, edgecolor="white", linewidth=1.2, zorder=3)
ax.set_xscale("log")
ax.set_xlim(10, 60000)
ax.set_yticks(y)
ax.set_yticklabels(labels)
ax.set_xlabel("wall-clock time (seconds, log scale)")
ax.set_title("Cost of the ILI benchmark on one NVIDIA A30 GPU")
ax.grid(axis="y", visible=False)

for yi, v, t in zip(y, vals, tags):
    ax.text(v * 1.25, yi, t, va="center", ha="left", fontsize=14,
            fontweight="bold", color="#111111", zorder=4)

fig.savefig(FIG / "runtime.pdf")
print("wrote", FIG / "runtime.pdf")
