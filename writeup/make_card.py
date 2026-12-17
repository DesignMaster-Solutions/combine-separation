"""Draw writeup/card.png (560x280): the one link that survives and the one that does not."""
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
a = pd.read_csv(HERE.parent / "out/by_draft_class.csv").set_index(["feature", "class"]).loc[("three_cone", "all")]
b = pd.read_csv(HERE.parent / "out/trait_or_noise.csv").set_index("test").loc[
    "retention -> other games' separation, all routes (to arrival)"]
plt.rcParams["font.family"] = ["Helvetica", "Arial", "DejaVu Sans"]
fig, ax = plt.subplots(figsize=(5.6, 2.8), dpi=200)
fig.subplots_adjust(0.05, 0.08, 0.95, 0.8)
fig.text(0.05, 0.87, "What goes with NFL separation?", fontsize=16, fontweight="bold", color="#0b0b0b")
for y, name, (r, lo, hi), c in [(1, "Faster 3-cone", (-a.spearman, -a.ci90_hi, -a.ci90_lo), "#2a78d6"),
                                (0, "Speed kept through the cut", (b.spearman, b.ci90_lo, b.ci90_hi), "#898781")]:
    ax.plot([lo, hi], [y, y], color=c, lw=4, solid_capstyle="round")
    ax.plot(r, y, "o", ms=14, color=c, markeredgecolor="white", markeredgewidth=2)
    ax.text(-0.28, y + 0.38, name, fontsize=13, color="#0b0b0b", va="center",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
    ax.text(0.72, y + 0.38, f"{r:+.2f}", fontsize=13, fontweight="bold", color="#0b0b0b", va="center", ha="right")
ax.axvline(0, color="#898781", lw=1, zorder=0)
ax.set_xlim(-0.3, 0.74)
ax.set_ylim(-0.35, 1.65)
ax.axis("off")
fig.savefig(HERE / "card.png")
