# R3 strategic interaction results

On 256 paired assessment starts, Rush prevented 121 goals under adaptive aim and 137 under the separately calibrated blind rule. The adaptive-minus-blind difference was **−6.25 percentage points**, with a 95% whole-start interval of **−9.38 to −3.52**. Against the six frozen learned actors on 128 separate starts, reactive release reduced the equal-pair demonstration-minus-control active-defense gap at 0° from **+7.55 to +0.26 pp**, a change of **−7.29 pp** (95% interval **−11.46 to −3.12**). Both intervals exclude zero and span the registered −5 pp materiality reference.

## R3a · matched-support aim

The 128 calibration starts yielded 943 releases in 1,024 assignments. Every keeper had a nonempty fit. Target probabilities were frozen separately for each keeper before the first assessment start. Each of 256 fresh assessment starts then received all 32 assignments. Adaptive and blind rules had identical pre-release state/action digests, pre-release contacts and release opportunities within every keeper and ID.

Against Rush, the calibration selected the left extreme on 45 releases and the right extreme on 54. On the 193 assessment releases, adaptive aim selected the extremes 100/93 times and fitted blind aim selected them 85/108 times. Total variation between realized target distributions was **7.77%**. The primary contrast therefore includes some marginal imbalance as well as state-dependent selection. Sixteen starts were prevented only under blind aim, zero only under adaptive aim and 240 had equal prevention. All four arms had 63 interceptions. Direct, uniform, fitted blind and adaptive yielded 144, 122, 74 and 58 on-target saves respectively. Every zero-error released ball would have scored with its trajectory fixed and contact removed.

| Keeper | Calibration releases / 128 | Assessment releases / 256 | Adaptive − fitted blind pp [95% CI] | Adaptive − uniform pp | Adaptive − direct pp | Target TV, % |
|---|---:|---:|---:|---:|---:|---:|
| greedy | 101 | 196 | -20.70 [-25.78, -15.62] | -35.94 | -42.19 | 9.18 |
| rush | 99 | 193 | -6.25 [-9.38, -3.52] | -25.00 | -33.59 | 7.77 |
| ppo-s0 | 128 | 256 | -2.73 [-4.69, -0.78] | -30.86 | -37.50 | 3.52 |
| ppo-s1 | 128 | 256 | -0.39 [-1.17, +0.00] | -25.39 | -33.98 | 4.30 |
| ppo-s2 | 128 | 256 | -1.56 [-3.12, -0.39] | -28.12 | -36.72 | 5.08 |
| sac-s0 | 128 | 256 | +0.00 [+0.00, +0.00] | -33.98 | -41.80 | 0.39 |
| sac-s1 | 106 | 208 | -10.94 [-14.84, -7.42] | -35.55 | -45.31 | 2.88 |
| sac-s2 | 125 | 250 | -5.08 [-7.81, -2.73] | -32.03 | -44.92 | 1.60 |

The comparison to fitted blind aim was smaller in magnitude than the uniform and continuous comparisons for every keeper. For SAC seed 0, the keeper conceded a goal on all 256 starts under both adaptive and fitted blind aim, giving a degenerate paired [0, 0] interval. For Rush the adaptive/fitted-blind mean static shot-segment clearances were 1.298/1.234 m. The corresponding observed swept clearances were 1.04553/1.04547 m. Each dynamic minimum ends at the actual terminal event, including first contact. Conditional release diagnostics exclude the shared interceptions. All aim counts, keeper-specific fits, release rates and discordances for each contrast are available in the files. [Frozen distributions](empirical/a/frozen_marginals.json) · [R3a cell and contrast results](empirical/a/summary.json)

## R3b · frozen-policy timing and uncertainty

At 0°, demo-initialized actors recorded 63 interceptions and 25 on-target saves with fixed release across 384 assignments. Controls recorded 36 and 23. With reactive release, both groups had zero interceptions. Demo-initialized actors made one on-target save and controls made zero. The signed primary timing effect was negative on 32 physical IDs, positive on 10 and zero on 86 after averaging within each ID across the three pairs.

Each number below is a change in an all-assigned gap. The final column subtracts the 0° timing effect from the 4° timing effect.

| Gap | Reactive − fixed at 0°, pp [95% CI] | Reactive − fixed at 4°, pp [95% CI] | Timing × uncertainty, pp [95% CI] |
|---|---:|---:|---:|
| Demo − control, active defense | -7.29 [-11.46, -3.12] | -4.43 [-8.59, -0.26] | +2.86 [-0.78, +6.51] |
| Demo − control, prevention | -7.29 [-11.46, -3.12] | -1.82 [-5.99, +2.34] | +5.47 [+1.56, +9.64] |
| Rush − Angle, active defense | -42.19 [-50.78, -33.59] | -40.62 [-49.22, -32.03] | +1.56 [-3.91, +7.03] |
| Rush − Angle, prevention | -42.19 [-50.78, -33.59] | -25.78 [-33.59, -18.75] | +16.41 [+8.59, +24.22] |

For the learned panel, the three-way active-defense interval includes zero. The larger secondary prevention interaction includes natural misses and off-target contacts. The learned actors had heterogeneous fixed-timing histories. In matched seed order 1843001101, 1843001102, 1843001103, the demo-minus-control active-defense gaps at fixed/0° were +24.22, +6.25 and −7.81 pp. At reactive/0° they were 0, +0.78 and 0 pp. Opposite changes for individual pairs limit generalization from the mean. [Per-seed gaps and all 36 cells](empirical/b/summary.json)

### Outcome decomposition

Each learned row pools the three actors for description (384 assignments). Each reference row uses 128. I is interception before release, S is an on-target save, C is contact with an off-target shot, M is an untouched natural miss and G is a goal. Every cell had zero truncations. Active defense is (I+S)/N. Prevention is (I+S+C+M)/N. Every S in this table prevented a verified shot-fixed goal. Every C contacted a trajectory that would otherwise have missed.

| Keeper | Timing | Error | Pressure releases | I | S | C | M | G | Active, % | Prevention, % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Demo | fixed | 0° | 0 | 63 | 25 | 0 | 0 | 296 | 22.92 | 22.92 |
| Demo | fixed | 4° | 0 | 63 | 20 | 4 | 99 | 198 | 21.61 | 48.44 |
| Demo | reactive | 0° | 197 | 0 | 1 | 0 | 0 | 383 | 0.26 | 0.26 |
| Demo | reactive | 4° | 197 | 0 | 8 | 0 | 127 | 249 | 2.08 | 35.16 |
| Control | fixed | 0° | 0 | 36 | 23 | 0 | 0 | 325 | 15.36 | 15.36 |
| Control | fixed | 4° | 0 | 36 | 25 | 4 | 115 | 204 | 15.89 | 46.88 |
| Control | reactive | 0° | 118 | 0 | 0 | 0 | 0 | 384 | 0.00 | 0.00 |
| Control | reactive | 4° | 118 | 0 | 3 | 0 | 133 | 248 | 0.78 | 35.42 |
| Rush | fixed | 0° | 0 | 33 | 21 | 0 | 0 | 74 | 42.19 | 42.19 |
| Rush | fixed | 4° | 0 | 33 | 23 | 3 | 26 | 43 | 43.75 | 66.41 |
| Rush | reactive | 0° | 87 | 0 | 0 | 0 | 0 | 128 | 0.00 | 0.00 |
| Rush | reactive | 4° | 87 | 0 | 4 | 0 | 48 | 76 | 3.12 | 40.62 |
| Angle | fixed | 0° | 0 | 0 | 0 | 0 | 0 | 128 | 0.00 | 0.00 |
| Angle | fixed | 4° | 0 | 0 | 11 | 0 | 40 | 77 | 8.59 | 39.84 |
| Angle | reactive | 0° | 0 | 0 | 0 | 0 | 0 | 128 | 0.00 | 0.00 |
| Angle | reactive | 4° | 0 | 0 | 11 | 0 | 40 | 77 | 8.59 | 39.84 |
| Stationary ghost | fixed | 0° | 0 | 0 | 0 | 0 | 0 | 128 | 0.00 | 0.00 |
| Stationary ghost | fixed | 4° | 0 | 0 | 0 | 0 | 43 | 85 | 0.00 | 33.59 |
| Stationary ghost | reactive | 0° | 0 | 0 | 0 | 0 | 0 | 128 | 0.00 | 0.00 |
| Stationary ghost | reactive | 4° | 0 | 0 | 0 | 0 | 43 | 85 | 0.00 | 33.59 |

Pressure triggered on 197/384 demo and 118/384 control assignments at each reactive noise scale. Rush triggered on 87/128, while Angle and the ghost triggered on zero. Across all Rush releases at 0°, mean depth moved from 10.26 m (95 fixed releases) to 11.19 m (128 reactive releases), and mean time moved from 1.389 to 1.336 s. Different release denominators matter here. On the 87 pressure releases the mean ball/keeper positions were (13.72, 0.10)/(18.44, 0.04) m and their incoming velocities were (4.35, 0.00)/(−4.16, 0.11) m/s. The cell results include release and pressure-only depth, time, position and velocity for every actor. Momentum is represented by velocity in this mass-free model.

The stationary ghost remains visible to adaptive aim and the pressure rule, with contact disabled. At 4° it recorded 43 natural misses and 85 goals per timing condition. A genuinely absent keeper could induce a different aim or release. The shot-fixed calculation instead removes contact after an actual release, holding its origin, velocity, time and endpoint fixed. It is undefined for interceptions.

## Execution and verification

The prospective registration was published and read back on GitHub at d59ae2b7c81f7f409adac72fc4e825405665911b before the first scientific reset. Both invocations recorded this exact source and seal SHA-256 9cfabeaddd3cf4b40b6e4c9a63751d1b3436ed07ecd8fb958dbe5f56f880cb1e. The independent R3b schedule was fixed before R3a collection. Both studies completed on a single CPU numerical thread per worker with zero training updates and zero retries. All post-run analysis below uses saved evidence.

| Study | Physical IDs | Completed / registered | Steps / ceiling | Uncompressed ledger bytes | External time / ceiling |
|---|---:|---:|---:|---:|---:|
| R3a | 128 calibration + 256 assessment | 9,216 / 9,216 | 379,697 / 1,474,560 | 29,317,294 | 128.54 / 1,800 s |
| R3b | 128 assessment | 4,608 / 4,608 | 193,267 / 737,280 | 15,116,799 | 64.13 / 1,800 s |

R3a calibration used 42,623 transitions and assessment used 337,074. R3b had 4,344 actual releases. Each study stayed below its 64 MiB ledger cap. Entry receipts record measured free disk and available memory, pinned runtime, source seal and all six loaded actor hashes. Output directories and invocation records were created exclusively. The known reservation inventory included the other teams' registered ranges. Undisclosed off-host reservations are outside its coverage. [Allocation and RNG inventory](allocations.json) · [Validation of 63 mechanical tests](validation.json) · [R3a completion](empirical/a/complete.json) · [R3b completion](empirical/b/complete.json)

The physical source is the accepted reactive-release commit a877c359da0172abb26932c198aa13f28b290ef4. The R3a hook replaces target choice only for blind arms. The R3b worker uses the original reactive and accuracy hooks directly. All physical source hashes are sealed. R3a reloaded the original three PPO and three SAC C1 checkpoints and verified trained parameter hashes. R3b reloaded the six native terminal actors at 102,400 from 98ef9303d850f331d132d80269579497581eab3b and matched the prior frozen deployment hashes at fa18e7ff2fe824aafb62e490f6ce61a20930882e. Source checkpoints, archive members, SHA-256 identities and deterministic policy constructors are recorded in the registration and loader. [Physics parent](https://github.com/assortedsphinx6/football-1v1-rl/commit/a877c359da0172abb26932c198aa13f28b290ef4) · [Original C1 loader](https://github.com/assortedsphinx6/football-1v1-rl/blob/1dc8913a413fbc203ad5f72c272fde21a6582b2a/results/m3_failure_modes/gate_c1_v2/run.py) · [Native actor archive](https://github.com/assortedsphinx6/football-1v1-rl/blob/98ef9303d850f331d132d80269579497581eab3b/results/m3_failure_modes/demo_init_scientific/native_evidence.zip) · [Previous weight receipt](https://github.com/assortedsphinx6/football-1v1-rl/blob/fa18e7ff2fe824aafb62e490f6ce61a20930882e/results/learned_shot_accuracy/empirical/complete.json) · [Actor identities and configuration](../../configs/r3.json) · [Loader](panel.py)

The primary intervals use 20,000 paired whole-ID bootstrap draws and condition on the fixed keepers and the realized R3a calibration. Secondary intervals are unadjusted. The finite R3a fit and assessment marginal mismatch limit attribution to state-dependent choice. The three R3b seed pairs support a frozen-policy deployment comparison. These experiments do not measure adaptation from further training or human shot behavior.

### Reproduce the readback

From this result checkout, use Python 3.11.4 and NumPy 2.2.6. The verifier reads both compressed ledgers, checks every decompressed byte against its completion receipt, checks the sealed source and all assignments, reconstructs the physical latents, calibration and aim choices, checks paired pre-release digests, shot geometry, outcome counts and resource accounting, and independently recomputes every paired interval. Pre-release hashes establish equality of the recorded histories. The published ledgers do not store per-frame raw states and actions for a new physics replay. Offline readback requires neither external checkpoints nor simulator calls.

```sh
python -B results/r3/verify.py
```

For source review, the prospective test command and runtime are in the validation record. The R3a native mechanical fixture requires the six accepted official-01 checkpoint ZIPs via R3_M3_MODELS. The R3b fixture requires the Git objects for the native archive and prior weight receipt. The sealed empirical entry points have been consumed. [Protocol and source commands](PROTOCOL.md) · [Seal](seal.json) · [Offline verifier](verify.py) · [Readback receipt](empirical/readback.json) · [R3a evidence](empirical/a) · [R3b evidence](empirical/b)

## Remaining work and proposed owner checklist

Mark both R3 first-wave allocations consumed and both deployment studies complete. Keep R3c at design stage. R4 has published the separate Section 8 confirmation and reachability work. R7 owns isolated hook parity and event ordering. R3 owns a later combined factorial after hook acceptance and a separate owner release. Calibration needs known-intention observations or explicitly synthetic parameters. New SAC fits depend on R2 findings, R7 acceptance, device budgeting and a separately released training protocol. [Four R3c designs and candidate resource envelopes](R3C.md) · [R4 Section 8](https://github.com/assortedsphinx6/football-1v1-rl/blob/84c8f5b08bfc99b9e96968917ba9ba8c83c54434/results/r4/section8/README.md) · [R4 reachability readback](https://github.com/assortedsphinx6/football-1v1-rl/blob/08cc25868d7647b07d2e5673c0d95daab03f7678/results/r4/r1b/evidence/readback.json)
