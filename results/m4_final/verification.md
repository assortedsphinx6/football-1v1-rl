# D1 frozen offline goalkeeper evaluation

**GO for the D2 notebook and integration review.** The primary IID difference averaged −2.67 percentage points for IQL minus BC. The direction varied by paired seed. All six authorized endpoints and all outcomes are included.

The accepted C2 commit was `16b66bc8a970a22149a8255056f88816de7e8337`. The existing dataset and fit verifiers passed, the 11 direct dependency pins matched, pip check passed, and original checkpoint bytes matched their portable copies. The evaluator authenticated both configurations, the full set inventory, raw dataset and existing M3 ledger before and after deployment. Static observation checks compared two independent checkpoint loads for all six policies. Default invocation and an incorrect digest were tested with environment construction disabled. Allocation bounds matched the shared bank definitions.

The observer recorded 9,000 resets and 368,861 steps in 39.464 seconds, including model loading and ledger writes. Each policy completed 500 direct, 500 dribbling and 500 adaptive encounters. The shared rollout used deterministic Actor.forward in inference mode on CPU with one thread. No optimizer, collection, fit or online training guard fired. All rewards, flags, IDs, terminal witness digests, physical clocks, finite terminal geometry and per-policy/bank step totals reconciled. Zero truncations. The raw ledger SHA-256 is `09c0b2085411749bd4c90f3b6cbdf64384a912d6050a529b4acee4658a31cd27`. Original artifacts remain under `artifacts/m4-mixed-paired-v1/final-01/`. Recheck the published tables with `.venv/bin/python results/m4_final/verify.py`. A CSV readback check initially compared an in-memory pandas column-axis label absent from CSV. Normalizing that label fixed verification without changing results or rerunning evaluation.

## Fixed-policy outcomes

| Policy | Population | Goals | Saves | Pre-shot interceptions | Misses | Truncations | Prevention % | Conditional shot-save % | Mean return | Mean steps |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bc-s0 | iid | 471 | 501 | 28 | 0 | 0 | 52.9 | 51.54 | 0.058 | 40.45 |
| bc-s0 | direct | 217 | 268 | 15 | 0 | 0 | 56.6 | 55.26 | 0.132 | 38.21 |
| bc-s0 | dribbling | 254 | 233 | 13 | 0 | 0 | 49.2 | 47.84 | -0.016 | 42.69 |
| bc-s0 | adaptive | 469 | 11 | 20 | 0 | 0 | 6.2 | 2.29 | -0.876 | 43.02 |
| bc-s1 | iid | 336 | 594 | 70 | 0 | 0 | 66.4 | 63.87 | 0.328 | 38.84 |
| bc-s1 | direct | 146 | 315 | 39 | 0 | 0 | 70.8 | 68.33 | 0.416 | 36.61 |
| bc-s1 | dribbling | 190 | 279 | 31 | 0 | 0 | 62.0 | 59.49 | 0.240 | 41.07 |
| bc-s1 | adaptive | 403 | 45 | 52 | 0 | 0 | 19.4 | 10.04 | -0.612 | 41.74 |
| bc-s2 | iid | 443 | 536 | 21 | 0 | 0 | 55.7 | 54.75 | 0.114 | 40.49 |
| bc-s2 | direct | 200 | 288 | 12 | 0 | 0 | 60.0 | 59.02 | 0.200 | 38.22 |
| bc-s2 | dribbling | 243 | 248 | 9 | 0 | 0 | 51.4 | 50.51 | 0.028 | 42.76 |
| bc-s2 | adaptive | 447 | 30 | 23 | 0 | 0 | 10.6 | 6.29 | -0.788 | 43.31 |
| iql-s0 | iid | 559 | 439 | 2 | 0 | 0 | 44.1 | 43.99 | -0.118 | 42.22 |
| iql-s0 | direct | 289 | 209 | 2 | 0 | 0 | 42.2 | 41.97 | -0.156 | 40.35 |
| iql-s0 | dribbling | 270 | 230 | 0 | 0 | 0 | 46.0 | 46.00 | -0.080 | 44.09 |
| iql-s0 | adaptive | 498 | 1 | 1 | 0 | 0 | 0.4 | 0.20 | -0.992 | 44.35 |
| iql-s1 | iid | 294 | 600 | 106 | 0 | 0 | 70.6 | 67.11 | 0.412 | 38.23 |
| iql-s1 | direct | 127 | 321 | 52 | 0 | 0 | 74.6 | 71.65 | 0.492 | 36.19 |
| iql-s1 | dribbling | 167 | 279 | 54 | 0 | 0 | 66.6 | 62.56 | 0.332 | 40.26 |
| iql-s1 | adaptive | 377 | 55 | 68 | 0 | 0 | 24.6 | 12.73 | -0.508 | 41.01 |
| iql-s2 | iid | 477 | 475 | 48 | 0 | 0 | 52.3 | 49.89 | 0.046 | 40.60 |
| iql-s2 | direct | 222 | 246 | 32 | 0 | 0 | 55.6 | 52.56 | 0.112 | 38.31 |
| iql-s2 | dribbling | 255 | 229 | 16 | 0 | 0 | 49.0 | 47.31 | -0.020 | 42.90 |
| iql-s2 | adaptive | 446 | 16 | 38 | 0 | 0 | 10.8 | 3.46 | -0.784 | 42.63 |

## Paired seeds and scenarios

| Population | BC mean ± SD % | IQL mean ± SD % | IQL−BC by seed (pp) | Mean ± seed SD (pp) | Conditional 95% interval for mean (pp) |
|---|---:|---:|---|---:|---|
| direct | 62.47 ± 7.41 | 57.47 ± 16.28 | -14.4, +3.8, -4.4 | -5.00 ± 9.11 | [-7.12, -2.88] |
| dribbling | 54.20 ± 6.84 | 53.87 ± 11.13 | -3.2, +4.6, -2.4 | -0.33 ± 4.29 | [-2.65, 1.99] |
| iid | 58.33 ± 7.12 | 55.67 ± 13.57 | -8.8, +4.2, -3.4 | -2.67 ± 6.53 | [-4.24, -1.10] |
| adaptive | 12.07 ± 6.72 | 11.93 ± 12.14 | -5.8, +5.2, +0.2 | -0.13 ± 5.51 | [-1.47, 1.20] |

Conditional intervals use the M3 normal approximation to matched per-ID differences, with equal direct/dribbling stratum weights on IID. For the mean policy contrast we first average the three paired differences on each ID. Seed SD describes three initializations on one training dataset. [Per-seed and secondary conditional intervals](paired.csv) · [IID-minus-adaptive gaps in pp](gaps.csv)

## Historical comparisons

| Policy | IID prevention % | Adaptive prevention % |
|---|---:|---:|
| angle | 54.3 | 0.8 |
| greedy | 73.9 | 34.2 |
| ppo-s0 | 37.5 | 0.0 |
| ppo-s1 | 32.1 | 0.0 |
| ppo-s2 | 32.9 | 0.0 |
| random | 27.3 | 0.0 |
| rush | 84.0 | 42.0 |
| sac-s0 | 41.0 | 0.0 |
| sac-s1 | 72.4 | 27.2 |
| sac-s2 | 46.7 | 4.0 |
| stationary | 24.6 | 0.0 |
| Expected per-encounter mixture | 62.68 | 22.24 |

The benchmark weights greedy/rush/angle/random at 0.4/0.2/0.2/0.2 per matched scenario. It exceeded the across-seed means of both offline methods on IID and adaptive encounters. The strong rush and greedy policies remain informative absolute references. All M3 results come from the previously published ledger. PPO/SAC learned online from reward and 204,800 transitions per fit. BC/IQL consumed heuristic-labeled actions on one fixed dataset with 5,000 minibatches each. Different access, budgets and prior information preclude causal efficiency comparisons. The M3 bank outcomes were already known before detailed M4 design.

## Interpretation

Seed 1 produced the strongest IID result for each method. Its IQL policy recorded 106 interceptions and 600 shot saves versus BC’s 70 and 594. Seed 0 went the other way, with IQL at 2 interceptions and 439 saves versus BC’s 28 and 501. IQL therefore did not consistently increase proactive interception. Adaptive prevention fell sharply for every checkpoint, including to 0.4% for IQL seed 0.

C2 validation NLL/RMSE averaged 0.680/0.342 for BC and 0.703/0.346 for IQL. Greedy pre-shot versus flight RMSE was 0.116/0.276 for BC and 0.109/0.346 for IQL. Mean endpoint IQL ESS fractions were 98.84% on training and 97.95% on validation; minimum endpoint target-Q values were approximately −1.649 and −1.387. Those diagnostics describe imitation and offline value fitting. They do not identify a cause of the observed seed differences in shot saves or interceptions. No policy selection, tuning, new M3 evaluation or notebook execution occurred.
