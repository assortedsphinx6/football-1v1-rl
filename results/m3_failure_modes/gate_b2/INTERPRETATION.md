# Gate B2 · prospective pursuit on matched demonstration states

**December 5, 2026 · submitted for independent Coordinator 03 review.** On the same 7,990 pre-release observations, SAC seed 1 commanded **3.559 m/s toward the ball** on average. SAC seeds 0 and 2 commanded **3.549 and 1.291 m/s away**. Seed 1 led both peers in each of the four demonstrator groups. The paired SAC–PPO differences changed sign across seeds. These comparisons isolate how the frozen policies act when shown the same states. Earlier visitation may have shaped the policies themselves. [Published protocol, Section I](../HANDOFF.md#i-exact-proposed-gate-b-protocol--decision-requested) · [Action and contrast summaries](outputs/action_phase.csv)

## Primary result

Closing command is the dot product of projected desired keeper velocity and the unit vector from the keeper to the ball at the start of the step. The physical-coordinate calculation restores x and y with scales 25 and 12 m, applies the production radial actuator to the submitted action, then multiplies by 4.5 m/s. All 9,245 directions were defined. The recorded keeper velocity comes from the demonstrator and incorporates acceleration and wall constraints. Its mean closing component was **+2.477 m/s pre-release and +0.718 m/s in flight**, common to every endpoint.

| Endpoint | Deterministic pre-release mean (m/s) | Pre-release p10 / p50 / p90 | Stochastic pre-release mean (m/s) | Deterministic flight mean (m/s) |
|---|---:|---:|---:|---:|
| PPO 0 | +0.806 | −0.600 / +0.974 / +1.969 | +0.480 | +0.250 |
| PPO 1 | −0.277 | −2.611 / −0.324 / +1.951 | −0.190 | −0.372 |
| PPO 2 | +0.847 | +0.104 / +0.899 / +1.580 | +0.505 | +0.010 |
| SAC 0 | −3.549 | −4.241 / −3.653 / −2.685 | −3.329 | +0.157 |
| SAC 1 | +3.559 | +2.538 / +3.896 / +4.333 | +3.438 | −1.096 |
| SAC 2 | −1.291 | −3.959 / −2.335 / +3.328 | −1.251 | +0.574 |

| Paired deterministic pre-release difference (m/s) | Mean | p10 | p50 | p90 |
|---|---:|---:|---:|---:|
| SAC 0 minus PPO 0 | −4.355 | −5.494 | −4.458 | −3.072 |
| SAC 1 minus PPO 1 | +3.837 | +1.538 | +3.909 | +6.515 |
| SAC 2 minus PPO 2 | −2.138 | −4.618 | −3.362 | +2.039 |
| SAC 1 minus SAC 0 | +7.108 | +6.024 | +7.483 | +8.230 |
| SAC 1 minus SAC 2 | +4.851 | +0.007 | +6.130 | +8.063 |

Each contrast uses within-row differences before taking its quantiles. SAC 2 commanded pursuit on some states despite its negative mean. SAC 1 changed sign in flight. The seed-1 result is therefore specific to the pre-release question. Uniform transition weighting gives longer demonstrator encounters more influence. The population comprises 240 complete episodes on 96 starts, including 1,255 incoming flight rows. The CSV reports counts, means and p10/p50/p90 for all rows, each phase, each behavior and every behavior–phase cell. None of the endpoint policies visited these states as part of this probe.

## Action distribution and reflection

The frozen PPO policy uses a Gaussian followed by tanh and its stored-preimage Jacobian correction. SAC uses its native squashed diagonal Gaussian and SB3's epsilon-stabilized Box log density. The same CPU standard normals were applied to each endpoint's own mean and standard deviation. Each sampled entropy is the mean negative **joint** log density of the unprojected native Box draws, in nats. PPO's independent 32-node quadrature means were 1.273, 1.152 and 1.284. Negative differential entropy is possible for a concentrated continuous distribution. The eight draws measure within-state dispersion and carry no information about temporal persistence. [Pinned action implementation](../../../src/football_rl/ppo_actions.py) · [Diagnostic implementation](run.py)

| Endpoint | Deterministic / sampled norm > 1 | Sampled any component ≥0.99 in magnitude | Per-state RMS spread, submitted → projected | Sampled entropy (nats) | Mean projected reflection error (m/s) |
|---|---:|---:|---:|---:|---:|
| PPO 0 | 0.00% / 26.67% | 0.94% | 0.767 → 0.728 | 1.272 | 1.701 |
| PPO 1 | 0.26% / 29.74% | 1.27% | 0.744 → 0.702 | 1.150 | 2.321 |
| PPO 2 | 0.00% / 26.34% | 0.85% | 0.768 → 0.729 | 1.283 | 1.336 |
| SAC 0 | 76.76% / 75.07% | 22.82% | 0.224 → 0.187 | −2.792 | 2.993 |
| SAC 1 | 79.04% / 77.90% | 18.26% | 0.237 → 0.196 | −2.345 | 2.343 |
| SAC 2 | 65.32% / 66.99% | 23.47% | 0.219 → 0.193 | −3.376 | 5.724 |

The Euclidean norm can exceed one while both components lie well inside the Box. Projection reduced spread for all six endpoints. It preserved substantial variation in PPO draws and often affected both the advancing and retreating SAC policies. Spread is RMS Euclidean distance from each state's eight-draw centroid, in unit-command coordinates, averaged over states. This measures compression in action space. It cannot establish that different draws produced an identical physical trajectory.

Reflection negates indices 1, 3, 5, 7, 9 and 11 (all lateral positions and velocities) and maps the predicted action's y component back. The last column measures the length of the difference between projected desired velocities, averaged over rows. All six exhibited directional asymmetry, most strongly SAC 2 on this measure. Reflection consistency alone cannot establish optimality. All rows passed exact double-reflection input and action checks. At each endpoint, 144 separately evaluated duplicate observations across 48 common resets also recovered their reference action exactly after double reflection. These controls used existing row evaluations. [Signed reflection components, distances and quantiles](outputs/reflection.csv)

## Value estimates

SAC's mean absolute difference between its two online soft-Q predictions at **recorded / sampled policy actions** was **0.0588 / 0.0591**, **0.0810 / 0.0735** and **0.0603 / 0.0571** by seed. The recorded actions use SB3's Box-to-critic scaling and the sampled actions use the actor's native tanh output. The twin gap describes prediction consistency. A calibrated uncertainty estimate would require an independent accuracy reference. PPO's mean external-return V(s) was **−0.2421, −0.2132 and −0.2892** on the same rows. Its value target has a different interpretation from SAC's entropy-regularized Q. [Value and twin-critic breakdowns](outputs/critic_disagreement.csv)

## Hypothesis disposition

| ID | What the matched endpoint evidence changes |
|---|---|
| H1 · early SAC entropy | Unresolved. Endpoint SAC densities were more concentrated than PPO densities under their respective conventions. The step-zero and first-trough networks remain unavailable. Endpoint entropy cannot identify early entropy or the cause of the trough. |
| H2 · pursuit persistence | Strengthened for the narrower prediction that SAC 1 commands more pre-release pursuit than each peer on the same observations. Two PPO seeds also commanded positive mean closing, which weakens a universal PPO retreat account. Persistence, arrival and interception under bounded acceleration remain unresolved. |
| H3 · PPO value and update quality | Unresolved. V(s) describes the endpoint estimate on demonstration states. The probe supplies neither PPO's on-policy return targets nor its historical advantages and optimizer steps. |
| H4 · replay and rare successes | Unresolved. The seed-1 action difference survives matched probe inputs. Earlier replay exposure, sampling and representation learning remain possible contributors. |
| H5 · action projection and observability | Strengthened for endpoint projection, within-state dispersion loss and reflection asymmetry. Frequent projection coexists with opposing SAC closing commands, weakening projection frequency alone as an account of direction. The value of hidden attacker information remains unresolved. |
| H13 · visitation and interpretation | The matched contrast weakens a purely compositional reading of the seed-1 command difference on these states. It leaves open encounter-level consequences, the distribution of policy-visited states and historical seed effects. |

## Execution and review

One CPU worker with one Torch/BLAS thread completed the probe in **34.94 s** with **319.44 MiB** peak resident memory. All 105 authenticated source, metadata and endpoint file hashes matched before and after execution. Inputs included the six official ZIPs, the M4 partition and the installed SB3 Python sources. Each policy was reconstructed from authenticated config and strict tensor-only checkpoint state, and verified against its official reloaded learner-state hash before and after measurement. The data reader selected only ascending training rows for tensor inputs. The common normal array had SHA-256 `52374a15d3f71b0877687a8d5089dff1e6e147804c510db67e148c0cf9f669e3`. [Command, sources, row digest and provenance](outputs/provenance.json)

Counters reconcile to **55,470 original and 55,470 mirrored deterministic rows**, **443,760 stochastic draws**, **27,735 PPO value rows**, and **27,735 recorded / 221,880 sampled SAC twin-critic pairs**. The runner enforced inference mode, froze parameters and guarded environment, scenario-generation, gradient and optimizer calls. All 22 forbidden-call counters were zero. Validation, final-bank and fresh-ID counters were zero. An independent readback checked all 4,755 compact summary rows, the five paired mean differences across all 15 groups, the six official parameter digests and each persisted input hash. All acceptance checks passed. [Execution receipts](outputs/checks.json)

**Independent review.** Coordinator 03 should review the five paired pre-release contrasts, the actuator and reflection controls, and the distinction between endpoint commands and historical trajectories, then record the B2 disposition. [Consolidated research register](../../../docs/handoffs/m3_failure_mode_investigation.md)
