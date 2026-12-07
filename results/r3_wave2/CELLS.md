# Wave-two cell results

All rates below use assigned encounters unless a release denominator appears explicitly. Intervals resample complete physical starts. The geometry analysis also preserves its four balance strata. Exact counts and full cell geometry are in the [offline reconstruction of the registered summary](evidence/summary.json).

## Geometry-only aim

Each keeper faced 256 starts per aim rule. Goal counts come first for the original actual-keeper rule, then for the nominal-keeper comparator. The effect uses nominal minus actual. Interceptions and release geometries matched on every paired start.

| Keeper | Releases per arm | Goals actual / nominal | Goal difference, pp [95% CI] | Aim changed / releases | Mean keeper velocity at release, m/s |
|---|---:|---:|---:|---:|---|
| greedy | 190 | 159 / 159 | +0.00 [+0.00, +0.00] | 1/190 | (-4.118, -0.030) |
| rush | 191 | 146 / 96 | -19.53 [-24.61, -14.84] | 156/191 | (-3.916, 0.090) |
| ppo-s0 | 256 | 256 / 256 | +0.00 [+0.00, +0.00] | 45/256 | (-0.899, -0.048) |
| ppo-s1 | 256 | 256 / 256 | +0.00 [+0.00, +0.00] | 51/256 | (-0.695, 0.362) |
| ppo-s2 | 256 | 256 / 256 | +0.00 [+0.00, +0.00] | 60/256 | (-0.769, 0.226) |
| sac-s0 | 256 | 256 / 256 | +0.00 [+0.00, +0.00] | 132/256 | (0.024, 0.663) |
| sac-s1 | 210 | 179 / 177 | -0.78 [-2.34, +0.78] | 84/210 | (-3.938, -0.216) |
| sac-s2 | 253 | 252 / 243 | -3.52 [-5.86, -1.56] | 152/253 | (-0.090, 0.315) |

### Selected target counts

Columns follow goal-plane ordinates −3.4, −1.7, 0, +1.7 and +3.4 m. Counts are conditional on a shot. Pre-release interceptions have no selected target.

| Keeper | Actual keeper | Nominal keeper | Mean depth, m | Mean release time, s |
|---|---|---|---:|---:|
| greedy | 89, 0, 0, 0, 101 | 90, 0, 0, 0, 100 | 10.19 | 1.37 |
| rush | 96, 0, 0, 0, 95 | 90, 0, 0, 0, 101 | 10.20 | 1.37 |
| ppo-s0 | 173, 0, 0, 0, 83 | 128, 0, 0, 0, 128 | 9.86 | 1.64 |
| ppo-s1 | 179, 0, 0, 0, 77 | 128, 0, 0, 0, 128 | 9.86 | 1.64 |
| ppo-s2 | 188, 0, 0, 0, 68 | 128, 0, 0, 0, 128 | 9.86 | 1.64 |
| sac-s0 | 234, 0, 0, 0, 22 | 128, 0, 0, 0, 128 | 9.86 | 1.64 |
| sac-s1 | 135, 2, 1, 0, 72 | 105, 0, 0, 0, 105 | 10.07 | 1.46 |
| sac-s2 | 192, 0, 0, 0, 61 | 128, 0, 0, 0, 125 | 9.86 | 1.62 |

## Risk-aware aim

Each cell includes eight shot innovations for each of 64 starts. The static rule uses the actual keeper's position. I, S, C, M and G denote pre-release interceptions, on-target saves, off-target contacts, untouched natural misses and goals. Active defense counts I+S. Prevention counts I+S+C+M. T denotes truncations.

| Keeper | Aim | I | S | C | M | G | T | Five target counts among releases |
|---|---|---:|---:|---:|---:|---:|---:|---|
| rush | actual | 208 | 74 | 34 | 90 | 106 | 0 | 168, 0, 0, 0, 136 |
| rush | risk | 208 | 108 | 32 | 41 | 123 | 0 | 56, 64, 0, 56, 128 |
| angle | actual | 0 | 20 | 0 | 175 | 317 | 0 | 248, 0, 0, 0, 264 |
| angle | risk | 0 | 157 | 0 | 4 | 351 | 0 | 0, 256, 0, 256, 0 |

| Keeper | Risk − static goals, pp [95% CI] | Active defense | Natural misses | Off-target contacts |
|---|---:|---:|---:|---:|
| rush | +3.32 [+0.20, +6.84] | +6.64 [+1.95, +11.52] | -9.57 [-14.45, -5.08] | -0.39 [-3.52, +2.54] |
| angle | +6.64 [+2.15, +10.94] | +26.76 [+22.27, +31.45] | -33.40 [-37.11, -29.88] | +0.00 [+0.00, +0.00] |

### Release-conditioned forecasts

Forecast probabilities integrate over speed and shot error under extrapolated incoming keeper velocity. Report percentages as forecast / observed. Goal Brier score is the mean squared probability error. The full summary includes five fixed goal-probability calibration bins.

| Keeper | Aim | Releases | Goal, % | Contact, % | On target, % | Goal Brier |
|---|---|---:|---:|---:|---:|---:|
| rush | actual | 304 | 38.3 / 34.9 | 32.6 / 35.5 | 61.1 / 59.2 | 0.165 |
| rush | risk | 304 | 45.4 / 40.5 | 40.9 / 46.1 | 76.4 / 76.0 | 0.153 |
| angle | actual | 512 | 63.9 / 61.9 | 0.7 / 3.9 | 64.5 / 65.8 | 0.234 |
| angle | risk | 512 | 87.6 / 68.6 | 11.2 / 30.7 | 98.7 / 99.2 | 0.251 |

## Steering × release timing

Each cell has 128 assignments at zero angular error. Pressure-before-bait and pressure-during-bait describe the realized trajectory. The paired censoring table compares each reactive assignment to its paired fixed assignment to count opportunities preempted by pressure.

| Keeper | Steering | Timing | Goals | I | S | Baits | Switches | Pressure | Pressure before bait | Pressure during bait |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rush | A2 | fixed | 63 | 35 | 30 | 84 | 84 | 0 | 0 | 0 |
| rush | A2 | reactive | 121 | 0 | 7 | 84 | 84 | 87 | 6 | 0 |
| rush | A4 | fixed | 70 | 38 | 20 | 84 | 40 | 0 | 0 | 0 |
| rush | A4 | reactive | 127 | 0 | 1 | 84 | 40 | 86 | 6 | 12 |
| angle | A2 | fixed | 127 | 0 | 1 | 81 | 81 | 0 | 0 | 0 |
| angle | A2 | reactive | 127 | 0 | 1 | 81 | 81 | 0 | 0 | 0 |
| angle | A4 | fixed | 126 | 0 | 2 | 81 | 2 | 0 | 0 | 0 |
| angle | A4 | reactive | 126 | 0 | 2 | 81 | 2 | 0 | 0 | 0 |
| sac-s1 | A2 | fixed | 94 | 22 | 12 | 82 | 82 | 0 | 0 | 0 |
| sac-s1 | A2 | reactive | 126 | 0 | 2 | 82 | 82 | 66 | 4 | 0 |
| sac-s1 | A4 | fixed | 90 | 25 | 13 | 82 | 28 | 0 | 0 | 0 |
| sac-s1 | A4 | reactive | 126 | 0 | 2 | 82 | 28 | 72 | 4 | 10 |

| Keeper | Arm | Lost baits / fixed baits | Lost switches / fixed switches | All assigned |
|---|---|---:|---:|---:|
| rush | A2 | 0/84 | 0/84 | 128 |
| rush | A4 | 0/84 | 0/40 | 128 |
| angle | A2 | 0/81 | 0/81 | 128 |
| angle | A4 | 0/81 | 0/2 | 128 |
| sac-s1 | A2 | 0/82 | 0/82 | 128 |
| sac-s1 | A4 | 0/82 | 0/28 | 128 |

| Keeper | A4−A2 goals fixed, pp [95% CI] | A4−A2 goals reactive | Difference of differences |
|---|---:|---:|---:|
| rush | +5.47 [+0.78, +10.94] | +4.69 [+1.56, +8.59] | -0.78 [-7.03, +5.47] |
| angle | -0.78 [-2.34, +0.00] | -0.78 [-2.34, +0.00] | +0.00 [+0.00, +0.00] |
| sac-s1 | -3.12 [-7.81, +0.78] | +0.00 [-2.34, +2.34] | +3.12 [-0.78, +7.81] |
