# Shot Accuracy v1 empirical pilot

**At 4° of shot uncertainty, Rush’s goal-prevention lead over Angle against the adaptive attacker narrowed by 12.50 percentage points.** The paired 95% interval was −17.77 to −7.23 pp, entirely below the prespecified −5 pp materiality threshold. Rush still led by 32.42 pp at 4°, down from 44.92 pp at 0°. Both keepers prevented more goals at 4°.

## Where the change came from

Across the same 512 starts, Rush went from 230 to 377 preventions and Angle from 0 to 211. Angle therefore gained 64 more prevented goals than Rush. Of that 64-start difference, 36 came from the relative change in active defense (7.03 pp), and 28 came from natural misses and off-target contacts (5.47 pp).

Rush intercepted the same 138 starts at both scales. Its on-target saves went from 92 to 89, while Angle’s went from 0 to 33. This left Rush’s active-defense rate at 44.34% and Angle’s at 6.45% at 4°. On resolved on-target shots at 4°, Rush saved 89/224 (39.73%) and Angle saved 33/334 (9.88%). These denominators depend on who intercepted before release and where the adaptive attacker aimed.

At 4°, Rush benefited from 123 natural misses and made 27 contacts with shots that would have missed anyway. Angle benefited from 178 natural misses and made zero off-target contacts. Replaying each actual release without subsequent contact confirmed **89 goals saved by Rush and 33 by Angle**. Pre-release interceptions have no realized trajectory to replay. The stationary contact-disabled adaptive reference scored on 343 of 512 starts and missed on 169. The attacker still aimed in response to that ghost keeper.

## Outcome decomposition

Counts include every assigned encounter. Active defense is interceptions plus on-target saves, divided by assigned starts. Prevention also includes off-target contacts and natural misses. The fixed-shot column counts contacts that prevented a goal on that exact release. Every cell had zero truncations. The reference is an empty goal for direct and dribbling opponents and a stationary ghost for the adaptive opponent. The 2° and 8° adaptive cells use the registered 128-start subset. [All rates, denominators and contrasts](summary.json)

| Opponent | Degrees | Keeper | N | Interceptions | On-target saves | Off-target contacts | Natural misses | Goals | Active defense | Prevention | Fixed-shot goals saved |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| adaptive | 0 | Angle | 512 | 0 | 0 | 0 | 0 | 512 | 0.00% | 0.00% | 0 |
| adaptive | 0 | Reference | 512 | 0 | 0 | 0 | 0 | 512 | 0.00% | 0.00% | 0 |
| adaptive | 0 | Rush | 512 | 138 | 92 | 0 | 0 | 282 | 44.92% | 44.92% | 92 |
| adaptive | 2 | Angle | 128 | 0 | 1 | 0 | 28 | 99 | 0.78% | 22.66% | 1 |
| adaptive | 2 | Reference | 128 | 0 | 0 | 0 | 25 | 103 | 0.00% | 19.53% | 0 |
| adaptive | 2 | Rush | 128 | 43 | 15 | 4 | 15 | 51 | 45.31% | 60.16% | 15 |
| adaptive | 4 | Angle | 512 | 0 | 33 | 0 | 178 | 301 | 6.45% | 41.21% | 33 |
| adaptive | 4 | Reference | 512 | 0 | 0 | 0 | 169 | 343 | 0.00% | 33.01% | 0 |
| adaptive | 4 | Rush | 512 | 138 | 89 | 27 | 123 | 135 | 44.34% | 73.63% | 89 |
| adaptive | 8 | Angle | 128 | 0 | 25 | 0 | 52 | 51 | 19.53% | 60.16% | 25 |
| adaptive | 8 | Reference | 128 | 0 | 0 | 0 | 53 | 75 | 0.00% | 41.41% | 0 |
| adaptive | 8 | Rush | 128 | 43 | 27 | 3 | 29 | 26 | 54.69% | 79.69% | 27 |
| direct | 0 | Angle | 64 | 0 | 33 | 0 | 0 | 31 | 51.56% | 51.56% | 33 |
| direct | 0 | Reference | 64 | 0 | 0 | 0 | 0 | 64 | 0.00% | 0.00% | 0 |
| direct | 0 | Rush | 64 | 19 | 33 | 0 | 0 | 12 | 81.25% | 81.25% | 33 |
| direct | 4 | Angle | 64 | 0 | 30 | 0 | 5 | 29 | 46.88% | 54.69% | 30 |
| direct | 4 | Reference | 64 | 0 | 0 | 0 | 5 | 59 | 0.00% | 7.81% | 0 |
| direct | 4 | Rush | 64 | 19 | 32 | 2 | 2 | 9 | 79.69% | 85.94% | 32 |
| dribbling | 0 | Angle | 64 | 0 | 32 | 0 | 0 | 32 | 50.00% | 50.00% | 32 |
| dribbling | 0 | Reference | 64 | 0 | 0 | 0 | 0 | 64 | 0.00% | 0.00% | 0 |
| dribbling | 0 | Rush | 64 | 20 | 38 | 0 | 0 | 6 | 90.62% | 90.62% | 38 |
| dribbling | 4 | Angle | 64 | 0 | 33 | 0 | 5 | 26 | 51.56% | 59.38% | 33 |
| dribbling | 4 | Reference | 64 | 0 | 0 | 0 | 5 | 59 | 0.00% | 7.81% | 0 |
| dribbling | 4 | Rush | 64 | 20 | 34 | 1 | 2 | 7 | 84.38% | 89.06% | 34 |

## Paired uncertainty and controls

On the 512 adaptive primary IDs, 128 individual interactions were −1, 320 were zero and 64 were +1. The remaining possible values, −2 and +2, had zero observations. The registered bootstrap resampled whole IDs 20,000 times with PCG64 seed 1890200001. With no truncations, the truncation bounds both equal −12.50 pp. The following signed interactions use the same estimator. Sensitivity comparisons share exactly the same first 128 adaptive IDs.

| Descriptive comparison versus 0° | Starts | Interaction, pp | Paired 95% interval, pp |
|---|---:|---:|---:|
| Adaptive 2° | 128 | −10.94 | −19.53 to −2.34 |
| Adaptive 4° | 128 | −13.28 | −23.44 to −3.13 |
| Adaptive 8° | 128 | −28.91 | −39.84 to −17.97 |
| Direct 4° | 64 | +1.56 | −10.94 to +14.06 |
| Dribbling 4° | 64 | −10.94 | −21.88 to 0.00 |

The adaptive sensitivity estimates all point toward a smaller Rush advantage. The direct control is imprecise, and the dribbling interval reaches zero. Only the full 512-start adaptive contrast was primary. The inference concerns these two frozen positioning heuristics under fixed release timing and the specified angular-error model. A policy can influence adaptive aim. Holding position cannot force an earlier shot in this experiment. Four degrees is an engineered sensitivity condition.

## Execution and authentication

The macOS SAC LaunchAgent reported last exit status 0 with no PID. Its recorded PID 33508 was absent, the process-table check found no SAC worker, and the completion receipt matched the launch seal. Before pilot execution, local and remote research heads matched accepted commit `6276ee0c954f88e7d13d76df6950c4bcafe8b1e7`. The source worktree was clean. The pinned Python 3.11.4 environment imported NumPy 2.2.6, Gymnasium 1.2.2 and this worktree’s package. The registered directory did not exist. The intervals were checked against 24 previously published ranges and 19 individual seeds, the updated owner checklist and the new QA head. The owner reported no additional known private reservations.

One invocation ran on December 6, 2026, from 12:21:04 to 12:21:29 Chicago time. It used the registered runner with `--execute-approved-pilot`, all four numerical-thread environment variables set to 1, and its 1,800-second watchdog. The outer invocation recorded start and exit and was prepared to capture in-flight consumption on exception. The runner completed **4,608 encounters, 640 distinct starts and 194,212 simulator steps in 25.00 s**, with zero retries, training updates or truncations. The invocation including interpreter setup took 25.53 s. No simulator run was needed for verification.

The published gzip ledger reproduces all 3,321,217 original trace bytes. Its **uncompressed SHA-256** is `fd9aa5c96fc5bfbeaeeb0f83163a486566969b2dac449f30376972ebaec5f880`. The summary is a byte copy of the runner output. The execution receipt binds both files, the verifier, registration and implementation to SHA-256 hashes. The read-only verifier independently checked all assignment keys, 24 cell decompositions, total steps and six paired estimates and bootstrap intervals. To repeat the check, run `python results/shot_accuracy_v1/empirical/verify.py` from this results commit with the pinned NumPy environment. [Execution receipt](receipt.json) · [Lossless encounter ledger](encounters.jsonl.gz) · [Read-only verifier](verify.py) · [Registration](../../../configs/shot_accuracy_v1.json)

**Owner checklist update proposed.** Mark the single heuristic pilot complete and its allocation consumed. The material decrease in the adaptive Rush advantage is a result for this simulator and these registered starts. A fresh replication or timing intervention would require its own allocation.
