# All six SAC learning curves

Each evaluation row describes 100 scheduled starts. Steps are online transitions. Counts equal percentages on these banks. A dash denotes an undefined retention fraction when the initial set is empty.

## Diagnostic outcomes

| Seed | Arm | Step | Interceptions | Saves | Misses | Goals | Prevention (%) |
|---|---|---|---|---|---|---|---|
| 1843001101 | Control | 0 | 0 | 28 | 0 | 72 | 28.0 |
| 1843001101 | Control | 10240 | 0 | 20 | 0 | 80 | 20.0 |
| 1843001101 | Control | 25600 | 0 | 29 | 0 | 71 | 29.0 |
| 1843001101 | Control | 51200 | 0 | 24 | 0 | 76 | 24.0 |
| 1843001101 | Control | 102400 | 0 | 43 | 0 | 57 | 43.0 |
| 1843001101 | Demo | 0 | 21 | 48 | 0 | 31 | 69.0 |
| 1843001101 | Demo | 10240 | 0 | 22 | 0 | 78 | 22.0 |
| 1843001101 | Demo | 25600 | 0 | 41 | 0 | 59 | 41.0 |
| 1843001101 | Demo | 51200 | 6 | 26 | 0 | 68 | 32.0 |
| 1843001101 | Demo | 102400 | 23 | 53 | 0 | 24 | 76.0 |
| 1843001102 | Control | 0 | 0 | 22 | 0 | 78 | 22.0 |
| 1843001102 | Control | 10240 | 0 | 22 | 0 | 78 | 22.0 |
| 1843001102 | Control | 25600 | 0 | 33 | 0 | 67 | 33.0 |
| 1843001102 | Control | 51200 | 4 | 55 | 0 | 41 | 59.0 |
| 1843001102 | Control | 102400 | 16 | 49 | 0 | 35 | 65.0 |
| 1843001102 | Demo | 0 | 25 | 46 | 0 | 29 | 71.0 |
| 1843001102 | Demo | 10240 | 0 | 24 | 0 | 76 | 24.0 |
| 1843001102 | Demo | 25600 | 0 | 24 | 0 | 76 | 24.0 |
| 1843001102 | Demo | 51200 | 23 | 54 | 0 | 23 | 77.0 |
| 1843001102 | Demo | 102400 | 18 | 48 | 0 | 34 | 66.0 |
| 1843001103 | Control | 0 | 0 | 26 | 0 | 74 | 26.0 |
| 1843001103 | Control | 10240 | 0 | 10 | 0 | 90 | 10.0 |
| 1843001103 | Control | 25600 | 3 | 33 | 0 | 64 | 36.0 |
| 1843001103 | Control | 51200 | 16 | 45 | 0 | 39 | 61.0 |
| 1843001103 | Control | 102400 | 17 | 42 | 0 | 41 | 59.0 |
| 1843001103 | Demo | 0 | 21 | 46 | 0 | 33 | 67.0 |
| 1843001103 | Demo | 10240 | 0 | 3 | 0 | 97 | 3.0 |
| 1843001103 | Demo | 25600 | 0 | 32 | 0 | 68 | 32.0 |
| 1843001103 | Demo | 51200 | 0 | 48 | 0 | 52 | 48.0 |
| 1843001103 | Demo | 102400 | 14 | 42 | 0 | 44 | 56.0 |

## Fixed terminal banks

| Seed | Arm | Bank | Interceptions | Saves | Misses | Goals | Prevention (%) |
|---|---|---|---|---|---|---|---|
| 1843001101 | Control | fresh | 0 | 50 | 0 | 50 | 50.0 |
| 1843001101 | Control | adaptive | 0 | 0 | 0 | 100 | 0.0 |
| 1843001101 | Demo | fresh | 24 | 47 | 0 | 29 | 71.0 |
| 1843001101 | Demo | adaptive | 22 | 8 | 0 | 70 | 30.0 |
| 1843001102 | Control | fresh | 15 | 40 | 0 | 45 | 55.0 |
| 1843001102 | Control | adaptive | 14 | 9 | 0 | 77 | 23.0 |
| 1843001102 | Demo | fresh | 26 | 46 | 0 | 28 | 72.0 |
| 1843001102 | Demo | adaptive | 22 | 10 | 0 | 68 | 32.0 |
| 1843001103 | Control | fresh | 19 | 48 | 0 | 33 | 67.0 |
| 1843001103 | Control | adaptive | 14 | 8 | 0 | 78 | 22.0 |
| 1843001103 | Demo | fresh | 12 | 46 | 0 | 42 | 58.0 |
| 1843001103 | Demo | adaptive | 14 | 4 | 0 | 82 | 18.0 |

## AUC, endpoint change and adaptive generalization

| Seed | Arm | AUC interception / prevention (pp) | Diagnostic final − initial (pp), interception / prevention | Adaptive − fresh (pp), interception / prevention |
|---|---|---|---|---|
| 1843001101 | Control | 0.00 / 29.45 | 0.00 / 15.00 | 0.00 / -50.00 |
| 1843001101 | Demo | 9.05 / 45.40 | 2.00 / 7.00 | -2.00 / -41.00 |
| 1843001102 | Control | 5.50 / 48.83 | 16.00 / 43.00 | -1.00 / -32.00 |
| 1843001102 | Demo | 14.38 / 56.73 | -7.00 / -5.00 | -4.00 / -40.00 |
| 1843001103 | Control | 10.85 / 47.38 | 17.00 / 33.00 | -5.00 / -45.00 |
| 1843001103 | Demo | 4.55 / 42.12 | -7.00 / -11.00 | 2.00 / -40.00 |

## Online training discovery

| Seed | Arm | First training interception step | First diagnostic detection step | Resolved training episodes | Interceptions | Saves | Misses | Goals | Interception incidence |
|---|---|---|---|---|---|---|---|---|---|
| 1843001101 | Control | None observed | None observed | 2316 | 0 | 797 | 0 | 1519 | 0.00% |
| 1843001101 | Demo | 28149 | 0 | 2433 | 135 | 843 | 0 | 1455 | 5.55% |
| 1843001102 | Control | 23793 | 51200 | 2420 | 122 | 948 | 0 | 1350 | 5.04% |
| 1843001102 | Demo | 29612 | 0 | 2454 | 237 | 895 | 0 | 1322 | 9.66% |
| 1843001103 | Control | 26838 | 25600 | 2457 | 205 | 1034 | 0 | 1218 | 8.34% |
| 1843001103 | Demo | 34298 | 0 | 2408 | 139 | 897 | 0 | 1372 | 5.77% |

## Interception retention on shared diagnostic IDs

| Seed | Arm | Step | Current | Initial | Retained / lost from initial | Outside initial set | First seen at checkpoint | Distinct ever | Fraction of initial retained |
|---|---|---|---|---|---|---|---|---|---|
| 1843001101 | Control | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | — |
| 1843001101 | Control | 10240 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | — |
| 1843001101 | Control | 25600 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | — |
| 1843001101 | Control | 51200 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | — |
| 1843001101 | Control | 102400 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | — |
| 1843001101 | Demo | 0 | 21 | 21 | 21 / 0 | 0 | 21 | 21 | 1.000 |
| 1843001101 | Demo | 10240 | 0 | 21 | 0 / 21 | 0 | 0 | 21 | 0.000 |
| 1843001101 | Demo | 25600 | 0 | 21 | 0 / 21 | 0 | 0 | 21 | 0.000 |
| 1843001101 | Demo | 51200 | 6 | 21 | 6 / 15 | 0 | 0 | 21 | 0.286 |
| 1843001101 | Demo | 102400 | 23 | 21 | 17 / 4 | 6 | 6 | 27 | 0.810 |
| 1843001102 | Control | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | — |
| 1843001102 | Control | 10240 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | — |
| 1843001102 | Control | 25600 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | — |
| 1843001102 | Control | 51200 | 4 | 0 | 0 / 0 | 4 | 4 | 4 | — |
| 1843001102 | Control | 102400 | 16 | 0 | 0 / 0 | 16 | 15 | 19 | — |
| 1843001102 | Demo | 0 | 25 | 25 | 25 / 0 | 0 | 25 | 25 | 1.000 |
| 1843001102 | Demo | 10240 | 0 | 25 | 0 / 25 | 0 | 0 | 25 | 0.000 |
| 1843001102 | Demo | 25600 | 0 | 25 | 0 / 25 | 0 | 0 | 25 | 0.000 |
| 1843001102 | Demo | 51200 | 23 | 25 | 20 / 5 | 3 | 3 | 28 | 0.800 |
| 1843001102 | Demo | 102400 | 18 | 25 | 17 / 8 | 1 | 0 | 28 | 0.680 |
| 1843001103 | Control | 0 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | — |
| 1843001103 | Control | 10240 | 0 | 0 | 0 / 0 | 0 | 0 | 0 | — |
| 1843001103 | Control | 25600 | 3 | 0 | 0 / 0 | 3 | 3 | 3 | — |
| 1843001103 | Control | 51200 | 16 | 0 | 0 / 0 | 16 | 13 | 16 | — |
| 1843001103 | Control | 102400 | 17 | 0 | 0 / 0 | 17 | 2 | 18 | — |
| 1843001103 | Demo | 0 | 21 | 21 | 21 / 0 | 0 | 21 | 21 | 1.000 |
| 1843001103 | Demo | 10240 | 0 | 21 | 0 / 21 | 0 | 0 | 21 | 0.000 |
| 1843001103 | Demo | 25600 | 0 | 21 | 0 / 21 | 0 | 0 | 21 | 0.000 |
| 1843001103 | Demo | 51200 | 0 | 21 | 0 / 21 | 0 | 0 | 21 | 0.000 |
| 1843001103 | Demo | 102400 | 14 | 21 | 14 / 7 | 0 | 0 | 21 | 0.667 |

Checkpoint zero counts as the initial observation. Later first detections are newly observed interception behavior at those diagnostic starts. Physical feasibility on unsampled policies and the timing of behavioral changes between checkpoints are unmeasured. The training discovery column uses the first completed training interception and is right-censored at 102,400 when absent.
