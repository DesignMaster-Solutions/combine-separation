"""Do the Combine signals of 04 hold inside each draft class?

04 found reversal entry speed and the timed 3-cone on the pooled sample, after trying several features.
A signal a team can use in March should keep its sign in every class. The stopwatch needs no tracking, so
the 3-cone is read on every WR with a time and 30+ routes, not only on the ones 04 could track.
Run after 04_combined.py (reads out/combined_vs_separation.csv).
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("comb", HERE / "04_combined.py")
comb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comb)
DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "../data/nfl-big-data-bowl-2027")
OUT = HERE.parent / "out"


def perm_p(x, y, rng, draws: int = 5000) -> float:
    """How often shuffled separation looks at least this strong."""
    a, b = x.rank().to_numpy(), y.rank().to_numpy()
    r = abs(np.corrcoef(a, b)[0, 1])
    return float(np.mean([abs(np.corrcoef(a, rng.permutation(b))[0, 1]) >= r for _ in range(draws)]))


def timed(pl: pd.DataFrame, position: str) -> pd.DataFrame:
    r = pd.read_csv(DATA / "player_play.csv", usecols=["nfl_id", "route_ran", "separation_at_pass_forward"]).dropna()
    r = r[r.nfl_id.isin(pl.loc[pl.nfl_position == position, "nfl_id"])]
    r["sep"] = r.separation_at_pass_forward - r.groupby("route_ran").separation_at_pass_forward.transform("mean")
    w = r.groupby("nfl_id").sep.agg(sep_over_route="mean", n_routes="size").query("n_routes >= 30")
    c = pd.read_csv(DATA / "combine_results.csv").set_index("nfl_id")[["three_cone"]]
    w = w.join(c)
    print(f"{position}: {len(w)} players with 30+ routes, {w.three_cone.notna().sum()} with a timed 3-cone")
    return w.dropna().reset_index()


def main() -> None:
    rng = np.random.default_rng(2027)
    pl = pd.read_csv(DATA / "players.csv", usecols=["nfl_id", "display_name", "nfl_position", "draft_year"])
    tracked = pd.read_csv(OUT / "combined_vs_separation.csv")[["nfl_id", "sep_over_route", "rev_entry_pooled"]]
    rows = []
    for f, d in [("rev_entry_pooled", tracked.dropna()), ("three_cone", timed(pl, "WR"))]:
        d = d.merge(pl, on="nfl_id", validate="one_to_one")
        d.to_csv(OUT / f"players_{f}.csv", index=False)
        for y, g in [("all", d), *d.groupby("draft_year")]:
            rho, lo, hi = comb.spearman_ci(g[f], g.sep_over_route)
            rows.append({"feature": f, "class": y, "n": len(g), "spearman": round(rho, 3), "ci90_lo": round(lo, 3),
                         "ci90_hi": round(hi, 3), "perm_p": round(perm_p(g[f], g.sep_over_route, rng), 3)})
    te = timed(pl, "TE")
    rho, lo, hi = comb.spearman_ci(te.three_cone, te.sep_over_route)
    rows.append({"feature": "three_cone", "class": "tight ends", "n": len(te), "spearman": round(rho, 3), "ci90_lo":
                 round(lo, 3), "ci90_hi": round(hi, 3), "perm_p": round(perm_p(te.three_cone, te.sep_over_route, rng), 3)})
    skipped = tracked.dropna().merge(pd.read_csv(DATA / "combine_results.csv")[["nfl_id", "three_cone"]], on="nfl_id")
    skipped = skipped[skipped.three_cone.isna()]
    print("tracked WRs without a timed 3-cone:", len(skipped), "rho",
          round(skipped.rev_entry_pooled.corr(skipped.sep_over_route, method="spearman"), 3) if len(skipped) > 4 else "")
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "by_draft_class.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
