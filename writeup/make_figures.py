"""Draw writeup/holds_up.png and writeup/three_cone.png from the CSVs written by analysis/04-10."""
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "out"
INK, MUTED, GRID, BLUE, GRAY = "#0b0b0b", "#52514e", "#e1e0d9", "#2a78d6", "#898781"
plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "text.color": INK, "axes.edgecolor": GRID,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": MUTED})


def pick(csv, flip=False, **where):
    df = pd.read_csv(OUT / csv)
    for k, v in where.items():
        df = df[df[k] == v]
    assert len(df) == 1, (csv, where, len(df))
    r = df.iloc[0]
    return (-r.spearman, -r.ci90_hi, -r.ci90_lo) if flip else (r.spearman, r.ci90_lo, r.ci90_hi)


T = "trait_or_noise.csv"
GROUPS = [
    ("Does it repeat in the player's other games?", [
        ("Separation, all routes", pick(T, test="sep_repeats, all routes")),
        ("Arrival speed at the cut", pick(T, test="entry_repeats (to arrival)")),
        ("Speed kept through the cut", pick(T, test="keep_repeats (to arrival)"))]),
    ("Does it go with separation?", [
        ("Kept speed, on the same routes", pick("game_breaks_summary.csv", x="game_retention", y="sep_over_route")),
        ("Kept speed, in other games", pick(T, test="retention -> other games' separation, all routes (to arrival)")),
        ("Arrival speed, in other games", pick(T, test="entry_speed -> other games' separation, all routes (to arrival)"))]),
    ("Does the Combine see NFL separation coming?", [
        ("Faster timed 3-cone", pick("by_draft_class.csv", flip=True, feature="three_cone", **{"class": "all"})),
        ("Reversal entry speed (10 Hz)", pick("by_draft_class.csv", feature="rev_entry_pooled", **{"class": "all"})),
        ("Speed kept in route drills (10 Hz)", pick("combine_vs_game_summary.csv", x="combine_retention", y="sep_over_route"))]),
]


def holds_up() -> None:
    fig, ax = plt.subplots(figsize=(9, 5.4), dpi=160)
    y = 0.0
    for title, rows in GROUPS:
        ax.text(-0.98, y, title, fontsize=11, fontweight="bold", va="center")
        for label, (r, lo, hi) in rows:
            y -= 1
            c = BLUE if lo > 0 else GRAY
            ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle="round")
            ax.plot(r, y, "o", ms=9, color=c, markeredgecolor="white", markeredgewidth=1.5)
            ax.text(-0.95, y, label, fontsize=10, va="center", color=MUTED)
            ax.text(0.76, y, f"{r:+.2f}", fontsize=10, va="center", ha="right")
        y -= 1.5
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_xlim(-1, 0.76)
    ax.set_ylim(y + 0.9, 0.7)
    ax.set_yticks([])
    ax.set_xticks([-0.2, 0, 0.2, 0.4, 0.6])
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.set_xlabel("Spearman correlation, 90% interval. Blue: interval above zero. Gray: it is not.", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(HERE / "holds_up.png")


def three_cone() -> None:
    d = pd.read_csv(OUT / "players_three_cone.csv")
    rho = pd.read_csv(OUT / "by_draft_class.csv").query("feature == 'three_cone' and `class` != 'tight ends'").set_index("class").spearman
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.9), dpi=160, sharex=True, sharey=True)
    for ax, (year, g) in zip(axes, d.groupby("draft_year")):
        ax.axhline(0, color=GRAY, lw=1)
        ax.plot(g.three_cone, g.sep_over_route, "o", ms=8, color=BLUE, markeredgecolor="white", markeredgewidth=1.2)
        for _, r in pd.concat([g.nlargest(1, "sep_over_route"), g.nsmallest(1, "sep_over_route")]).iterrows():
            right = r.three_cone > 6.93
            ax.annotate(r.display_name, (r.three_cone, r.sep_over_route), fontsize=8.5, color=INK,
                        xytext=(-7 if right else 7, 7), textcoords="offset points", ha="right" if right else "left")
        ax.set_title(f"{year} class, n={len(g)}, rho {rho[str(year)]:+.2f}", fontsize=10, loc="left")
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(0.12)
    axes[0].set_ylabel("Separation vs route average (yd)", fontsize=9.5)
    axes[1].set_xlabel("Timed 3-cone (seconds, faster to the left)", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(HERE / "three_cone.png")


holds_up()
three_cone()
