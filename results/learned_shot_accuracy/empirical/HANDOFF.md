# Learned goalkeeper robustness under stochastic shot accuracy

**The estimated demonstration-initialized SAC prevention advantage against the adaptive opponent widened by 2.08 percentage points at 4° of shot uncertainty. The paired 95% interval ran from −4.43 to +8.33 pp.** The fixed panel therefore leaves the direction of the change unresolved. The registered experiment specified an estimate and interval without a binary success threshold. All 4,608 encounters completed on the first invocation. [Registration](../PROTOCOL.md) · [Native receipt](complete.json)

## Primary result on the 128 shared adaptive starts

Each entry is a demonstration-minus-control prevention difference in percentage points, with its conditional 95% interval. The interaction subtracts the 0° difference from the 4° difference within each start. The bootstrap resampled the 128 physical starts 20,000 times, preserving all six learned policies and both conditions together.

| Policy seed | Gain at 0° | Gain at 4° | Change in gain |
|---|---:|---:|---:|
| 1843001101 | +23.44 [+16.41, +31.25] | +20.31 [+10.16, +30.47] | −3.13 [−11.72, +5.47] |
| 1843001102 | −4.69 [−11.72, +2.34] | +3.91 [−7.03, +14.84] | +8.59 [−1.56, +18.75] |
| 1843001103 | −7.81 [−13.28, −2.34] | −7.03 [−15.63, +0.78] | +0.78 [−7.03, +8.59] |
| Equal-pair mean | +3.65 [+0.26, +7.03] | +5.73 [−0.78, +11.98] | **+2.08 [−4.43, +8.33]** |

Across three actors per arm, control prevention increased from 81/384 (21.09%) to 187/384 (48.70%) and demonstration prevention from 95/384 (24.74%) to 209/384 (54.43%). Each denominator contains three evaluations of the same 128 physical starts. The difference between arms grew from 14 to 22 prevented goals over those 384 assignments. [All paired contrasts and intervals](paired_effects.csv)

## What accounted for the eight additional preventions

| Adaptive arm and uncertainty | Assigned | Intercepted before release | On-target saves | Off-target contacts | Natural misses | Goals | Shot-fixed goals saved |
|---|---:|---:|---:|---:|---:|---:|---:|
| Control, 0° | 384 | 54 | 27 | 0 | 0 | 303 | 27 |
| Demonstration, 0° | 384 | 71 | 24 | 0 | 0 | 289 | 24 |
| Control, 4° | 384 | 54 | 26 | 3 | 104 | 197 | 26 |
| Demonstration, 4° | 384 | 71 | 21 | 6 | 111 | 175 | 21 |

The demonstration arm intercepted 17 more starts at both settings. Its active-defense advantage (interceptions plus on-target saves) changed from +3.65 to +3.13 pp, an interaction of −0.52 pp [−2.60, +1.82]. Across 384 assignments per arm, the interaction decomposes into **zero** additional relative interceptions, **two fewer** relative on-target saves, **three more** relative off-target contacts and **seven more** relative natural misses. Shot-fixed goals saved agreed with on-target saves in every learned adaptive cell. This measure follows the actual released trajectory without subsequent keeper contact. An intercepted possession has no realized shot to replay. [All cell counts, release denominators and conditional save rates](cells.csv)

## Other opponents and references

| Opponent | Learned gain at 0° | Learned gain at 4° | Change, 95% interval | Rush-minus-Angle change, 95% interval |
|---|---:|---:|---:|---:|
| Adaptive, 128 starts | +3.65 | +5.73 | +2.08 [−4.43, +8.33] | −19.53 [−28.91, −10.16] |
| Direct, 64 starts | +6.77 | +3.65 | −3.13 [−8.85, +2.60] | −1.56 [−10.94, +7.81] |
| Dribbling, 64 starts | +10.94 | +10.42 | −0.52 [−7.29, +6.25] | −3.13 [−14.06, +7.81] |

On the same adaptive starts, Rush prevented 53/128 at 0° and 87/128 at 4°. Angle prevented 0/128 and 59/128. The Rush lead fell from 41.41 to 21.88 pp, in the direction observed in the earlier heuristic pilot. The stationary contact-disabled reference faced 128 goals at 0° and 86 goals plus 42 natural misses at 4°. The adaptive attacker still aimed in response to that reference’s position. The earlier SAC screen measured terminal fresh interception after online training. This experiment measures a deployment interaction in prevention, conditional on the six already-trained actors and a single error draw for each releasing physical start. The intervals quantify start-level uncertainty. [Earlier heuristic pilot](../../shot_accuracy_v1/empirical/HANDOFF.md) · [Complete numerical output](results.json)

## Authentication and consumption

The sealed command ran once at source `ec03ac4487e5694f3b4a39140eff1476d6d5b13c` under PID 72258. Entry preflight authenticated the published terminal SAC archive, six actor files, sealed sources and pinned runtime. Known local and published allocations were disjoint. The worker slot and output directory were free. External timing recorded 35.83 s elapsed, 34.11 s user CPU and 0.69 s system CPU. The native completion receipt recorded 35.279 s. [Preflight, process and artifact hashes](execution.json) · [Entry weight identities](entry.json)

| Resource or integrity check | Observed | Registered allocation |
|---|---:|---:|
| Encounters / outcome cells | 4,608 / 54 | 4,608 / 54 |
| Simulator transitions | 188,376 | ≤737,280 |
| Matched pre-release state and action histories | 2,304 | 2,304 |
| Changed final actor weights / learning updates | 0 / 0 | 0 / 0 |
| Raw ledger size | 3,778,186 bytes | ≤33,554,432 bytes |
| Serial CPU worker / numerical thread | 1 / 1 | 1 / 1 |
| End-to-end time | 35.83 s | ≤1,800 s |
| Available space before launch | 47,224,856,576 bytes | ≥1,073,741,824 bytes |

All assignments resolved, with zero truncations. Exact prefix hashes matched within each policy and physical start, including the action chosen on the release frame. Offline checks authenticated the ledger, terminal classifications, draw coupling, shot-fixed records and unchanged actor weights. They reproduced all registered estimates and intervals, then separately computed the primary from terminal rewards. The raw ledger SHA-256 is `06a33f1e9fe2507cf06b5bc94253c199e3fd7a4a994c09cb753295972cb4a431`. [Lossless encounter ledger](encounters.jsonl.gz) · [Offline verifier](verify.py) · [File hashes](evidence.sha256)

To verify the closed evidence from the worktree root using the pinned environment, run

```sh
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 MPLCONFIGDIR=/tmp/learned-accuracy-mpl \
    ../football-1v1-rl/.venv/bin/python -IB results/learned_shot_accuracy/empirical/verify.py
```
