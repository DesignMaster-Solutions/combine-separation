*NFL Big Data Bowl 2027, Open Track. Design Master Solutions LLC. Notebook: `designmasterdms/does-the-combine-see-separation` (reproduces every number below).*

## Who this is for

A receivers coach in March has a stack of Combine numbers and one question: **which of these will still be true when this player runs routes on Sundays?** For the first time the drills and the games are tracked at the same 10 Hz, so we can follow a movement from one to the other and test it.

**Short answer**

1. **Weight the 3-cone.** Receivers with a faster timed 3-cone get more separation in the NFL (-0.45, 27 WRs), with the same direction in the 2023, 2024 and 2025 classes. It is also the drill most of them skip: only 27 of the 93 receivers with 30+ NFL routes have a time.
2. **If he skipped it, read how fast he enters the turns** in the shuttle or an untimed 3-cone rep. That 10 Hz number points the same way (+0.37, 32 WRs), also in all three classes, but it rests on thinner evidence.
3. **Do not grade "smooth through the cut".** The speed a receiver keeps through a cut is a real habit, and it looks like it creates separation. It fails as soon as you test it on games it was not measured on.

![What holds up](https://raw.githubusercontent.com/DesignMaster-Solutions/combine-separation/main/writeup/holds_up.png)

## Data and target

- **Combine tracking:** 3-cone, short shuttle and receiver route drills.
- **Game tracking 2023-25**, joined to route, man/zone call and separation at the throw.
- **Target:** separation at the throw minus the average for that route type, averaged per player. A hitch and a go route open up very differently. Players need at least 30 routes; the median receiver has 226.
- **Statistic:** Spearman correlation with a 90% bootstrap interval that resamples players, not routes, because one receiver's routes are not independent.

Before asking what predicts separation, we checked that it is a trait at all. Split each receiver's games into two random halves: separation in one half goes with separation in the other at **+0.45** (94 WRs, +0.29 to +0.59). It is stable enough to be worth predicting.

## What the Combine gets right

![3-cone by class](https://raw.githubusercontent.com/DesignMaster-Solutions/combine-separation/main/writeup/three_cone.png)

| Combine number | class | WRs | Spearman vs separation | 90% interval |
|---|---|---|---|---|
| Timed 3-cone (lower is faster) | all | 27 | **-0.45** | -0.65 to -0.17 |
| | 2023 | 11 | -0.52 | -0.89 to +0.02 |
| | 2024 | 8 | -0.31 | -0.80 to +0.62 |
| | 2025 | 8 | -0.85 | -0.99 to -0.47 |
| Reversal entry speed, 10 Hz | all | 32 | **+0.37** | +0.07 to +0.63 |
| | 2023 | 12 | +0.14 | -0.42 to +0.67 |
| | 2024 | 10 | +0.48 | -0.06 to +0.80 |
| | 2025 | 10 | +0.48 | -0.14 to +0.93 |

<div></div>

**Reversal entry speed** is the tracking number: the peak speed a player carries into each near-180 degree turn of the 3-cone and shuttle, taken as his median. We also split every turn into braking, plant and re-acceleration. None of those phases beat the stopwatch.

One class alone proves little with 8 to 12 players. What matters is that the sign never flips. In a shuffle test the pooled results would appear by chance about 2% (3-cone) and 4% (entry speed) of the time. We tried about a dozen Combine features to find the second one, so treat it as a lead and the 3-cone as the finding.

## The idea that looked right and was not

Our first version of this writeup argued that *kept speed* gets receivers open. Here is why it was convincing, and what broke it.

The same detector runs on drills and games. On a route with a break (out, in, corner, post, slant, hitch), the break is the frame where the heading turns fastest. **Arrival speed** is the peak speed in the second before it. **Kept speed** is the slowest speed through the break divided by arrival speed. Both are adjusted for route type.

Measured on the same routes, kept speed does go with separation:

| same-route test | n | Spearman | 90% interval |
|---|---|---|---|
| per player | 60 WRs | +0.21 | +0.00 to +0.39 |
| man coverage minus zone | 2,421 routes | +0.07 | +0.00 to +0.13 |
| tracked defender within 5 yd, his distance held fixed | 188 routes | +0.15 | +0.06 to +0.24 |

<div></div>

That is a tidy story: keep your speed, beat your man. But one route feeds both columns. If the coverage busts, the receiver can glide through the cut *and* be open. To be a skill a team can draft, it has to hold in **other games**. So we measured movement in half of a player's games and separation in the other half, 200 random splits:

| test on games not used to measure the movement | WRs | Spearman | 90% interval |
|---|---|---|---|
| kept speed repeats | 59 | **+0.34** | +0.11 to +0.52 |
| arrival speed repeats | 59 | **+0.44** | +0.20 to +0.61 |
| kept speed goes with separation | 67 | **-0.06** | -0.24 to +0.12 |
| arrival speed goes with separation | 67 | +0.11 | -0.06 to +0.26 |

<div></div>

Kept speed is a habit, not an advantage. Some receivers tend to keep their speed and some tend to stop, and we find no sign that either group is more open in their other games. The same-route link describes plays that went well, not players who make them go well.

The Combine version adds nothing either. Across 51 receivers, speed kept in the route drills matches neither their speed kept in games (+0.05) nor their separation (+0.06). Arrival speed does carry over from drill to game (+0.25, +0.04 to +0.46), without buying separation.

## What a team can do with this

**In March**
- Give the timed 3-cone real weight for receivers, and ask for it at the pro day when a prospect skips it.
- For the ones who still do not run it, use reversal entry speed from any tracked shuttle or 3-cone rep as a provisional stand-in. Only 9 tracked receivers had no 3-cone time; the sign held there (+0.58), but 9 players are a hint, not a test.
- Use these numbers for receivers only. Among 16 tight ends with a time, the 3-cone showed almost nothing (-0.06). An earlier version of our sample mixed the two positions and blurred the result.

**During the season**
- Do not grade a receiver's separation on a few weeks. With about 113 routes per half the number repeats at 0.45. A standard projection says it takes roughly 300 routes to reach 0.70. Below that, coach the film, not the average.
- When a new movement metric "explains" separation, ask for it on games it was not measured on. That single check removed the most attractive result in this project.

## Limits

- The samples where Combine and NFL data meet are small (27 and 32 WRs). These are directions with honest intervals, not a ranking formula.
- The receivers here made it to NFL routes. Those who never did are invisible, which can hide or shrink Combine effects.
- A small link between kept speed and separation is still possible. Given how well each number repeats, a true correlation of 0.30 would show up as about 0.12, the edge of our interval. A large one is unlikely.
- The break detector needs a sharp turn (90 degrees per second), so it measures 5,066 of about 23,000 tracked break routes when it runs until the ball arrives, and 3,514 when it stops at the throw. Gentle breaks are not covered.
- Separation is measured at the throw, so it also carries quarterback timing and play design.

## Reproduce

Scripts `analysis/01` to `10` in the public repository (github.com/DesignMaster-Solutions/combine-separation, MIT) run in the attached Kaggle notebook on the competition data and print each table. `09_trait_or_noise.py` holds the other-games tests and checks itself on planted signal and pure noise before touching the data. Competition data is not redistributed.
