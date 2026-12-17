"""Is kept speed a trait a team can bet on? Out-of-sample checks on the break routes of 05.

05-08 correlate kept speed and separation measured on the SAME routes. Here:
  1. reliability: split each receiver's games in two halves, does kept speed repeat?
  2. cross-half: kept speed in one half vs separation in the OTHER half
  3. next season: value in season N vs separation in season N+1
  4. stable target: kept speed in one half vs separation on ALL routes in the other half's games
Tests 1-3 use the breaks of 05 (cut finished before the throw: 3,514 of 23,055 tracked break routes).
Test 4 is also run on breaks measured until the ball arrives, because most cuts finish after the throw.
Run after 05_game_breaks.py (reads out/game_breaks.csv).
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "../data/nfl-big-data-bowl-2027")
OUT = HERE.parent / "out"
MIN_HALF = 10    # break routes per half
MIN_SEASON = 10  # break routes per season
N_SPLITS = 200
N_BOOT = 1000
FEATS = ["entry_speed", "retention", "sep"]
# same per-player summaries as 05: median movement, mean separation
AGG = {"entry_speed": ("entry_speed", "median"), "retention": ("retention", "median"), "sep": ("sep", "mean")}


def rho(a, b) -> float:
    return float(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1])


def wr_routes() -> pd.DataFrame:
    p = pd.read_csv(DATA / "player_play.csv",
                    usecols=["game_id", "play_id", "nfl_id", "route_ran", "separation_at_pass_forward"]).dropna()
    pos = pd.read_csv(DATA / "players.csv")
    p = p[p.nfl_id.isin(pos.loc[pos.nfl_position == "WR", "nfl_id"])]
    v = p.separation_at_pass_forward
    return p.assign(sep_over_route=v - v.groupby(p.route_ran).transform("mean"))


def breaks_to_arrival(p: pd.DataFrame) -> Path:
    """05's detector, unchanged, with the window running to the catch point instead of the throw."""
    out = OUT / "game_breaks_to_arrival.csv"
    if not out.exists():
        spec = importlib.util.spec_from_file_location("gb", HERE / "05_game_breaks.py")
        gb = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gb)
        p = p[p.route_ran.isin(gb.BREAKS)]
        keys = set(p.set_index(["game_id", "play_id", "nfl_id"]).index)
        rows = [r for f in sorted(DATA.glob("game_tracking_*.csv")) for r in gb.season_breaks(f, keys, "pass_arrived")]
        pd.DataFrame(rows).merge(p, on=["game_id", "play_id", "nfl_id"]).to_csv(out, index=False)
    return out


def stable_target(br: pd.DataFrame, p: pd.DataFrame, label: str, rng) -> list[dict]:
    """Movement in half of a player's games vs all-route separation in the other half (no shared plays)."""
    allr = p.rename(columns={"sep_over_route": "sep"}).groupby(["nfl_id", "game_id"]).sep.agg(["sum", "size"])
    per_game = br.groupby(["nfl_id", "game_id"])[["entry_speed", "retention"]].agg(list)
    g = allr.join(per_game).reset_index()
    by = {k: d for k, d in g.groupby("nfl_id")}

    def once(ids) -> tuple[dict, int]:
        rec = []
        for pid in ids:
            d = by[pid]
            h = rng.permutation(len(d)) % 2 == 0
            for a, b in ((h, ~h), (~h, h)):
                mv = {f: [v for x in d.loc[a, f] if isinstance(x, list) for v in x] for f in ("entry_speed", "retention")}
                if len(mv["retention"]) >= MIN_HALF and d.loc[b, "size"].sum() >= 30:
                    rec.append((np.median(mv["entry_speed"]), np.median(mv["retention"]),
                                d.loc[b, "sum"].sum() / d.loc[b, "size"].sum(), pid))
        r = pd.DataFrame(rec, columns=["entry_speed", "retention", "sep", "pid"])
        return {f: rho(r[f], r.sep) for f in ("entry_speed", "retention")}, r.pid.nunique()

    ids = np.array(list(by))
    pts = [once(ids) for _ in range(N_SPLITS)]
    boot = pd.DataFrame([once(rng.choice(ids, len(ids)))[0] for _ in range(N_BOOT)])
    return [{"test": f"{f} -> other games' separation, all routes ({label})", "n_players": pts[0][1],
             "spearman": round(float(np.mean([x[0][f] for x in pts])), 3),
             "ci90_lo": round(boot[f].quantile(.05), 3), "ci90_hi": round(boot[f].quantile(.95), 3)}
            for f in ("entry_speed", "retention")]


def load(path: Path) -> pd.DataFrame:
    br = pd.read_csv(path)
    br["sep"] = br["sep_over_route"]
    for f in ["entry_speed", "retention"]:
        br[f] -= br.groupby("route_ran")[f].transform("mean")
    g = pd.read_csv(DATA / "games.csv", usecols=["game_id", "season"])
    return br.merge(g, on="game_id", validate="many_to_one")


def halves(br: pd.DataFrame, rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Random half of each player's games; both halves need MIN_HALF routes."""
    games = br[["nfl_id", "game_id"]].drop_duplicates()
    games = games.assign(u=rng.random(len(games)))
    games["half"] = games.groupby("nfl_id").u.rank() % 2
    d = br.merge(games[["nfl_id", "game_id", "half"]], on=["nfl_id", "game_id"])
    a, b = (x.groupby("nfl_id").agg(n=("sep", "size"), **AGG)
            for x in (d[d.half == 0], d[d.half == 1]))
    keep = a.index[a.n >= MIN_HALF].intersection(b.index[b.n >= MIN_HALF])
    return a.loc[keep], b.loc[keep]


def split_stats(br: pd.DataFrame, n_splits: int, rng) -> dict:
    out = {"keep_repeats": [], "entry_repeats": [], "sep_repeats": [], "keep_to_other_sep": [],
           "entry_to_other_sep": [], "n": []}
    for _ in range(n_splits):
        a, b = halves(br, rng)
        out["keep_repeats"].append(rho(a.retention, b.retention))
        out["entry_repeats"].append(rho(a.entry_speed, b.entry_speed))
        out["sep_repeats"].append(rho(a.sep, b.sep))
        out["keep_to_other_sep"].append((rho(a.retention, b.sep) + rho(b.retention, a.sep)) / 2)
        out["entry_to_other_sep"].append((rho(a.entry_speed, b.sep) + rho(b.entry_speed, a.sep)) / 2)
        out["n"].append(len(a))
    return {k: float(np.mean(v)) for k, v in out.items()}


def resample_players(br: pd.DataFrame, rng) -> pd.DataFrame:
    groups = dict(list(br.groupby("nfl_id")))
    ids = list(groups)
    return pd.concat([groups[p].assign(nfl_id=i) for i, p in enumerate(rng.choice(ids, len(ids)))])


def next_season(br: pd.DataFrame) -> pd.DataFrame:
    s = br.groupby(["nfl_id", "season"]).agg(n=("sep", "size"), **AGG)
    s = s[s.n >= MIN_SEASON].reset_index()
    nxt = s.assign(season=s.season - 1)
    return s.merge(nxt, on=["nfl_id", "season"], suffixes=("", "_next"))


def all_route_separation(rng) -> dict:
    """Does separation itself repeat when every WR route with a recorded value is used, not only breaks?"""
    p = wr_routes().rename(columns={"sep_over_route": "sep"}).assign(entry_speed=0.0, retention=0.0)
    vals, n = [], 0
    for _ in range(N_SPLITS):
        a, b = halves(p, rng)
        vals.append(rho(a.sep, b.sep))
        n = len(a)
    boot = []
    for _ in range(N_BOOT):
        a, b = halves(resample_players(p, rng), rng)
        boot.append(rho(a.sep, b.sep))
    print(f"all routes: {len(p)} routes, median per player {p.groupby('nfl_id').size().median():.0f}")
    return {"test": "sep_repeats, all routes", "n_players": n, "spearman": round(float(np.mean(vals)), 3),
            "ci90_lo": round(np.quantile(boot, .05), 3), "ci90_hi": round(np.quantile(boot, .95), 3)}


def self_check() -> None:
    """A planted trait must come back near 1, pure noise near 0."""
    rng = np.random.default_rng(1)
    pid = np.repeat(np.arange(60), 60)
    game = pid * 100 + np.tile(np.repeat(np.arange(12), 5), 60)
    trait = rng.normal(size=60)[pid]
    d = pd.DataFrame({"nfl_id": pid, "game_id": game, "retention": trait + rng.normal(size=3600) * .3,
                      "entry_speed": rng.normal(size=3600), "sep": trait + rng.normal(size=3600) * .3})
    r = split_stats(d, 5, rng)
    assert r["keep_repeats"] > .9 and r["keep_to_other_sep"] > .9, r
    assert abs(r["entry_repeats"]) < .3 and abs(r["entry_to_other_sep"]) < .3, r


def main() -> None:
    self_check()
    rng = np.random.default_rng(2027)
    p = wr_routes()
    br = load(OUT / "game_breaks.csv")
    late = load(breaks_to_arrival(p))
    print(f"breaks before the throw: {len(br)}, before the ball arrives: {len(late)}")
    point = split_stats(br, N_SPLITS, rng)
    boot = pd.DataFrame([split_stats(resample_players(br, rng), 1, rng) for _ in range(N_BOOT)])
    rows = [{"test": k, "n_players": round(point["n"]), "spearman": round(point[k], 3),
             "ci90_lo": round(boot[k].quantile(.05), 3), "ci90_hi": round(boot[k].quantile(.95), 3)}
            for k in point if k != "n"]
    ns = next_season(br)
    for a in FEATS:
        for b in ([a, "sep"] if a != "sep" else ["sep"]):
            x, y = ns[a], ns[b + "_next"]
            ids = ns.nfl_id.unique()
            idx = {p: np.flatnonzero(ns.nfl_id == p) for p in ids}
            bs = []
            for _ in range(N_BOOT):
                i = np.concatenate([idx[p] for p in rng.choice(ids, len(ids))])
                bs.append(rho(x.to_numpy()[i], y.to_numpy()[i]))
            rows.append({"test": f"{a}(N) -> {b}(N+1)", "n_players": len(ids), "spearman": round(rho(x, y), 3),
                         "ci90_lo": round(np.quantile(bs, .05), 3), "ci90_hi": round(np.quantile(bs, .95), 3)})
    rows.append(all_route_separation(rng))
    s = split_stats(late, N_SPLITS, rng)
    b = [split_stats(resample_players(late, rng), 1, rng) for _ in range(N_BOOT)]
    for k in ("keep_repeats", "entry_repeats"):
        v = [x[k] for x in b]
        rows.append({"test": k + " (to arrival)", "n_players": round(s["n"]), "spearman": round(s[k], 3),
                     "ci90_lo": round(np.quantile(v, .05), 3), "ci90_hi": round(np.quantile(v, .95), 3)})
    rows += stable_target(br, p, "to throw", rng) + stable_target(late, p, "to arrival", rng)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "trait_or_noise.csv", index=False)
    print(res.to_string(index=False))
    print("player-season pairs:", len(ns), " seasons:", sorted(br.season.unique()))


if __name__ == "__main__":
    main()
