# R2a numerical evidence

Every fixed assessment contains 100 assigned starts per cell. Counts therefore equal percentages. Interception is a pre-release event. Prevention includes interceptions, saves and misses. The tables follow the registered seed order and include every arm.

## Terminal paired differences

Differences are freeze minus ordinary in percentage points. Conditional percentile intervals resample shared physical starts, keeping every arm and seed together. IID resampling is stratified by opponent.

| Panel | Fresh interception | Fresh prevention | Adaptive interception | Adaptive prevention |
| --- | --- | --- | --- | --- |
| 1963001101 | -5.00 [-12.00, +1.00] | +6.00 [-7.00, +19.00] | +1.00 [-3.00, +5.00] | +2.00 [-3.00, +7.00] |
| 1963001102 | +2.00 [-5.00, +9.00] | -2.00 [-14.00, +10.00] | -1.00 [-9.00, +7.00] | +2.00 [-8.00, +11.02] |
| 1963001103 | +16.00 [+9.00, +23.00] | +39.00 [+27.00, +51.00] | +13.00 [+6.00, +20.00] | +20.00 [+11.00, +29.00] |
| Equal-pair mean | +4.33 [+0.00, +9.00] | +14.33 [+5.67, +22.67] | +4.33 [-0.67, +9.67] | +8.00 [+2.33, +13.67] |

## Diagnostic trajectories and retention

Five entries follow online transitions 0 / 10,240 / 25,600 / 51,200 / 102,400. An initial interception can disappear and later return. New denotes current interceptions outside the step-zero set. Post-thaw AUC averages the retained fractions at the first two strictly post-thaw checkpoints (25,600 and 51,200), time-normalized in percent.

| Seed | Arm | Interceptions | Prevention | Retained from step zero | Outside initial set | Post-thaw AUC (%) |
| --- | --- | --- | --- | --- | --- | --- |
| 1963001101 | ordinary | 13 / 0 / 0 / 2 / 5 | 62 / 19 / 37 / 42 / 68 | 13 / 0 / 0 / 2 / 2 | 0 / 0 / 0 / 0 / 3 | 7.69 |
| 1963001101 | freeze | 13 / 13 / 2 / 4 / 7 | 62 / 62 / 40 / 34 / 60 | 13 / 13 / 2 / 1 / 6 | 0 / 0 / 0 / 3 / 1 | 11.54 |
| 1963001102 | ordinary | 20 / 0 / 0 / 7 / 16 | 70 / 15 / 30 / 41 / 67 | 20 / 0 / 0 / 7 / 13 | 0 / 0 / 0 / 0 / 3 | 17.50 |
| 1963001102 | freeze | 20 / 20 / 0 / 1 / 10 | 70 / 70 / 16 / 41 / 62 | 20 / 20 / 0 / 0 / 8 | 0 / 0 / 0 / 1 / 2 | 0.00 |
| 1963001103 | ordinary | 21 / 0 / 1 / 0 / 5 | 75 / 31 / 15 / 41 / 40 | 21 / 0 / 1 / 0 / 4 | 0 / 0 / 0 / 0 / 1 | 2.38 |
| 1963001103 | freeze | 21 / 21 / 9 / 4 / 13 | 75 / 75 / 41 / 30 / 71 | 21 / 21 / 8 / 3 / 12 | 0 / 0 / 1 / 1 / 1 | 26.19 |

## Online discovery, exposures and costs

Discovery is time of first experienced training interception, censored at 102,400 if absent. Exposures count actual sampled terminal interception rows, including repeated selections. Gradient summaries and time-resolved exposure are available at every checkpoint.

| Seed | Arm | First interception | Training interceptions | Distinct sampled | Sampled occurrences | Actor updates | Online seconds | Evaluation and snapshot seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1963001101 | ordinary | 38796 | 42 | 41 | 732 | 101888 | 654.97 | 8.93 |
| 1963001101 | freeze | 912 | 122 | 119 | 4577 | 92160 | 556.62 | 7.78 |
| 1963001102 | ordinary | 40266 | 160 | 152 | 3135 | 101888 | 514.70 | 6.62 |
| 1963001102 | freeze | 768 | 93 | 86 | 2894 | 92160 | 408.55 | 6.02 |
| 1963001103 | ordinary | 27576 | 86 | 83 | 1524 | 101888 | 488.72 | 6.67 |
| 1963001103 | freeze | 972 | 212 | 209 | 9908 | 92160 | 404.95 | 6.28 |

## Physical behavior on the fresh and adaptive banks

Velocity is the duration-weighted actual keeper movement toward the pre-step ball during possession. Wall occupancy is the time fraction whose possession-step endpoint touches a keeper constraint. Release and flight steps are excluded.

| Seed | Arm | Fresh closing (m/s) | Fresh wall fraction | Adaptive closing (m/s) | Adaptive wall fraction |
| --- | --- | --- | --- | --- | --- |
| 1963001101 | ordinary | 2.72 | 0.00 | 2.65 | 0.00 |
| 1963001101 | freeze | 2.35 | 0.05 | 2.30 | 0.08 |
| 1963001102 | ordinary | 2.81 | 0.01 | 3.08 | 0.02 |
| 1963001102 | freeze | 3.05 | 0.00 | 3.10 | 0.00 |
| 1963001103 | ordinary | 2.95 | 0.00 | 2.92 | 0.00 |
| 1963001103 | freeze | 3.33 | 0.00 | 3.35 | 0.00 |

[All outcomes and retention](diagnostics.csv) · [Terminal decompositions](terminal.csv) · [Checkpoint optimizer, gradient and replay measures](optimizer_and_replay.csv) · [All per-cell counters and identities](reconciled.json) · [Original snapshots, receipt witnesses and ledgers](native_cells.zip)
