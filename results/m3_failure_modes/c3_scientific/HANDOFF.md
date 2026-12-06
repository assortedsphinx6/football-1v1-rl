# C3 scientific decision

**C3 failed its registered screen. Do not advance the matched E1 SAC training intervention on this evidence.** Stationary AR(1) exploration brought the frozen keepers 0.330 m closer to the ball at their closest pre-release approach. The registered target was 0.500 m. Wall occupancy increased by 11.31 percentage points against a 2-point limit. Pursuit lasted longer, but neither exploration arm intercepted on any of the ten physically feasible starts. [Complete paired results](PAIRED_RESULTS.md) · [Execution receipt](complete.json)

## Registered screen

The differences below are AR(1) minus white. Each of the 32 starts contributes equally after pairing the four noise realizations within each of four fixed policy fixtures. The intervals use 20,000 bootstrap draws stratified by opponent and clustered on physical start. The registered decision compares the four pooled point estimates with their inclusive thresholds.

| Measurement | White | AR(1) | Difference [95% interval] | Required | Result |
|---|---:|---:|---:|---:|---|
| Minimum swept pre-release gap | 9.299 m | 8.969 m | −0.330 [−0.449, −0.212] m | ≤ −0.500 m | Fail |
| Retreat duration | 0.996 s | 0.849 s | −0.147 [−0.183, −0.112] s | ≤ +0.100 s | Pass |
| Wall occupancy | 1.08% | 12.39% | +11.31 [+9.43, +13.25] pp | ≤ +2.00 pp | Fail |
| Unconditional prevention | 16.60% | 15.04% | −1.56 [−6.84, +3.71] pp | ≥ −2.00 pp | Pass |

The prevention point estimate passed its safeguard. Its uncertainty includes losses greater than the two-point tolerance. All 85 white and 77 AR preventions were saves after release. White conceded 427 goals and AR conceded 435. Neither arm recorded a miss or a pre-release interception. [Outcomes, release states and denominators](outcomes_and_release.csv)

| Fixture seed | Gap difference (m) | Retreat difference (s) | Wall difference (pp) | Prevention difference (pp) |
|---|---:|---:|---:|---:|
| 1003001001 | −0.443 | −0.191 | +14.03 | 0.00 |
| 1003001002 | −0.015 | +0.048 | +7.40 | −6.25 |
| 1003001003 | −0.476 | −0.200 | +10.89 | −3.91 |
| 1003001004 | −0.384 | −0.245 | +12.91 | +3.91 |

In fixture 1003001002 the closest-gap difference was near zero, retreat increased and prevention declined. Wall occupancy increased by more than the pooled tolerance in every fixture. All 65 registered pooled and fixture-specific contrasts, arm means and paired intervals are available at full precision. [Paired numerical results](contrasts.csv)

![Paired gap, retreat, wall and prevention effects for all four fixtures and the pooled panel](registered_screen.png)

## Motion, release and opportunity

The applied commands became smoother. As a descriptive check on the recorded pre-release intervals, the mean norm of the change between consecutive submitted commands fell from 1.128 to 0.349. The corresponding mean within-step change in keeper velocity was 0.404 versus 0.398 m/s. The acceleration cap still bound on 99.53% of white requests and 97.23% of AR requests across the full encounters. These trace summaries give command smoothness and actual movement separate physical meanings. [Motion readback](motion_descriptives.csv) · [Acceleration and saturation](PAIRED_RESULTS.md)

Mean keeper speed toward the ball rose from −0.129 to +0.125 m/s. The paired increase was +0.253 m/s [0.186, 0.323]. The longest uninterrupted bout at ≥1 m/s rose from 0.068 to 0.402 s, a difference of +0.334 s [0.292, 0.376]. Sustained-speed summaries are conditional on having any interval at ≥1 m/s. There were 176 such encounters under white noise and 350 under AR, with mean speeds of 1.223 and 1.803 m/s during pursuit. [Pursuit and closing-speed results](PAIRED_RESULTS.md)

All 512 encounters per arm reached release. Mean keeper position (x, y) was (23.693, −0.021) m under white and (22.983, −0.048) m under AR. Mean release velocity (vx, vy) was (−0.031, +0.023) versus (−0.646, +0.027) m/s. Mean release speed rose from 0.949 to 2.358 m/s. Velocity reports momentum per unit mass. The position and velocity means are taken at the incoming release decision. [Fixture-specific release measurements](outcomes_and_release.csv)

Rush intercepted 8 of the 32 starts, including five direct and three dribbling starts. It saved 17 released shots and conceded seven goals. On complete Rush release paths, the R1-A bounds identified two more feasible starts, one per opponent, and certified pre-release interception impossible on the other 22. That gives **10 reference-feasible, 22 impossible and zero unresolved** within the frozen model. A Rush interception is a constructive witness. The impossibility classifications come from the analytical lower bound on the full possession path. [Reference bounds and outcomes for every start](references.json)

| Population | Physical starts | Encounters per arm | White / AR interceptions | Mean gap, white / AR |
|---|---:|---:|---:|---:|
| Rush-interceptable | 8 | 128 | 0 / 0 | 8.506 / 8.366 m |
| Reference-feasible, including Rush | 10 | 160 | 0 / 0 | 8.477 / 8.280 m |
| All assigned starts | 32 | 512 | 0 / 0 | 9.299 / 8.969 m |

Each fixture had 32 deployments per arm on the Rush-interceptable subset and 40 on the reference-feasible subset. All eight fixture-by-arm conversion rates were zero on both subsets. The observed zero-interception contrast has a degenerate empirical bootstrap interval because every resampled start has zero conversions. The study gives no rate bound for new starts, noise paths or policy initializations. The four newly initialized fixtures received zero learning updates, so the effect of correlated exploration on SAC training remains unmeasured. [Fixture-specific opportunity gaps and conversion](opportunity_conversion.csv)

![Paired actual approach, uninterrupted pursuit, free acceleration, and interception effects](physical_response.png)

## Execution and custody

The approved scientific source was `4be3f9b1c38aa904a93074b6acfce9b53e9e7501` at frozen baseline `27527610ce9f31cf62d5ba95ccd2f526e74a1114`. The latest checklist was `577cfdc147ffa7dc32e0dfa346cff9aca4d772af` and the completed D1 handoff was `2e3c5d0349ab81906feaa1fda568a040ac6e428e`. The read-only preflight verified 13 local files, six installed modules and the pinned Python 3.11.4 runtime, checked published and locally known reservations and found an unused scientific directory. Entry free storage was 51,910,225,920 bytes. [Execution preflight and exact command](preflight.json) · [Registration](../gate_c3/registration.json)

Launchd ran the sealed driver directly as PID 25196 in service `org.footballrl.c3-scientific-v1`. The OS recorded one run and exit code 0. The scientific clock recorded 64.761 of 1,800 seconds. The driver used a single serial CPU worker, set Torch intra-op and inter-op threads to one, and confined numerical libraries to one thread. [Submitted job](job.plist) · [Launch identity](launch-state.txt) · [Final OS status](exit-state.txt)

| Budget | Consumed | Authorized |
|---|---:|---:|
| Policy encounters | 1,024 | 1,024 |
| Rush references | 32 | 32 |
| Simulator transitions | 47,978 (46,782 policy + 1,196 Rush) | 168,960 |
| Raw trace bytes | 52,921,677 | 536,870,912 |
| Learning updates | 0 | 0 |

The final inventory contains 1,066 raw files totaling 54,604,812 bytes. All 1,056 traces matched their recorded hashes and episode counts. Readback matched the scenario, steering and initial state across the physical-start block, the common innovation prefix and first action for all 512 pairs, and all four serialized policy fingerprints. Across the 512 paths at the first two fixed times, observed lag-one correlations on the two coordinates were 0.034/0.029 under white and 0.908/0.891 under AR. The registered analysis reproduced exactly from the saved encounter ledger, including all intervals and decision components. Fixed-time residual matching permits later divergence in states and submitted actions. [Integrity evidence](integrity.json) · [Accounting and hash readback](readback.json) · [Full raw inventory](raw_manifest.csv)

| Identity | SHA-256 |
|---|---|
| Registration | `fe10b8b817a4aa823b0273f6b24e08276e494fbc49a74c948529d8917ef5d3e1` |
| Native execution receipt | `6c5187f173dc6a3554095b52dc1f9395bf89bba3d5bdde4b442cdf0e9cf591d6` |
| Native numerical analysis | `a728523060d07507b8ae600b23786a8e5a4076f3c0b0c32ecfc6b977c296105d` |
| Uncompressed encounter ledger | `ef301ecfe575e40fc9b422ef3d0a8bbf54138ea2bd832e67439a83ed19bf859d` |
| Raw file inventory | `96a7d27bf528b4632c18bbfd05799c5c98a9a7546a12abfd22aca0d6f0c25a57` |

The complete raw traces and initialized state dictionaries are retained locally in `artifacts/c3-exploration-v1/`. The published compressed ledger reproduces the native encounter summaries byte-for-byte after decompression. [Encounter ledger](encounters.json.gz) · [Native analysis](analysis.json) · [Published evidence hashes](evidence.sha256)

**Proposed owner checklist disposition.** Close C3 with the gap and wall criteria failed, the retreat and prevention point safeguards passed, and zero policy conversions on ten feasible starts. Keep E1 unlaunched.
