# C3 · Does temporally correlated exploration bring an initialized keeper closer to the ball?

**Prospective, no-learning diagnostic.** The unit of physical comparison is a start. The intervention changes the temporal dependence of the standardized Gaussian residual fed into a fixed SAC actor. A smaller minimum pre-release ball–keeper gap is beneficial. The primary estimate includes every assigned policy encounter.

C2's native stochastic deployment shortened sustained PPO pursuit on all three fresh endpoints, by 0.525 s in the equal-seed contrast. R1-A certified pre-release opportunity on 19 of those 64 starts, with zero PPO conversions. The interrupted D1 study observed early prevention AUC gains of 8.75 and 2.75 pp in two seed pairs. Its sole training interception appeared on one diagnostic checkpoint and disappeared despite repeated replay exposure. These observations motivate changing temporal dependence directly. They leave C3's effect size and direction open. [C2](../fresh_batch/gate_c2/summary.json) · [R1-A](../fresh_batch/r1a/HANDOFF.md) · [D1](../d1_scientific/HANDOFF.md)

## Assignment and random streams

Use the byte-verified frozen configuration, native SAC policy class and actor construction on CPU. Each fixture is newly initialized under its registered Torch seed in a private RNG context. The actor, twin critics and target critics are frozen. Optimizer construction is disabled and the harness uses inference mode. Save the initialized state dictionaries and compare all policy tensor digests after each deployment. These four fixtures define a prospective fixed panel.

| Assignment | Registered value |
|---|---|
| Fixture seeds | 1,003,001,001 through 1,003,001,004 inclusive |
| Physical IDs | [950050000, 950050032), even direct and odd dribbling, 16 per opponent |
| Replications | Four per fixture and start, numbered 0–3 |
| Arms | White and stationary AR(1), ρ = 0.90 |
| Census | 32 Rush reference encounters and 4 × 32 × 4 × 2 = 1,024 policy encounters |
| Order | Ascending ID, one Rush witness, ascending fixture, ascending replicate, white then AR |
| Stopping | Fixed census, ≤160 steps/encounter and ≤168,960 total simulator transitions, zero updates |

Physical and steering latents come from the frozen scenario sampler using the assigned ID. Compare initial physical state, scenario latents and steering parameters across deployments. A separate NumPy PCG64 stream uses SeedSequence([33165031, fixture seed, physical ID, replicate]) and generates the full 160 × 2 float32 standard-normal path before actions. Regenerating or reusing its common prefix produces the same draws even if the paired episode ends earlier. Initialization, scenario, exploration and bootstrap streams are distinct. The allocation receipt records the published heads, local inventory scope and the historical intersection check. Recheck for subsequent or private reservations before release. [Allocation audit](allocations.json)

Starting with ε₀ = η₀ in both arms, use εₜ = ηₜ for white and εₜ = 0.90 εₜ₋₁ + √0.19 ηₜ for correlated exploration. Draw a new stationary initial value at each episode reset. With independent standard normals per time and axis, the AR residual has unit fixed-time variance by induction and lag-k correlation 0.90ᵏ. This describes the standardized process at fixed indices. Conditioning on the visited state, realized encounter length or survival changes the sampling population.

On each observed state use the native SAC actor's μ and exp(log σ), compute tanh(μ + σ ε), then use SB3's unscale_action. Submit that two-dimensional action to the original simulator with its ordinary Box clipping, Euclidean cap, wall projection and acceleration limit. The first paired action agrees exactly on a common start. Later states, means, scales and submitted marginal actions can diverge. Noise enters only before squashing.

## Primary estimand and decision

For each actual possession interval, let r₀ and r₁ be ball minus keeper position at its endpoints. Minimize ‖r₀ + u(r₁−r₀)‖ for u in [0,1], including the initial point and fractional contact endpoint. The primary outcome is the minimum such separation in metres up to release or pre-shot interception. A release decision occurs at step start. Its incoming point is the last possession point, and motion during that step is flight. A contact ends the trajectory at the physical contact surface. Use the observed minimum without projecting through the terminal event.

Compute AR minus white for each paired encounter, average four noise differences within fixture/start, then weight all four fixtures and all 32 starts equally. Publish all four fixture contrasts, arm means and the pooled contrast. For each metric use 20,000 paired percentile bootstrap draws with seed 33165032. Resample physical starts with replacement within opponent (16 each) and carry every fixture, arm and replicate at each drawn start together. Report 2.5% and 97.5% quantiles, conditional on the fixture panel and registered noise design. The 1,024 policy encounters do not constitute 1,024 independent starts.

The practical screen passes only when all four pooled point estimates meet these inclusive limits. Publish the direction, magnitude and interval for each regardless of disposition.

| AR minus white | Limit |
|---|---:|
| Mean minimum pre-release gap | ≤ −0.50 m |
| Mean pre-release retreat time per encounter | ≤ +0.10 s |
| Mean pre-release wall-time fraction | ≤ +0.02 |
| Unconditional prevention probability | ≥ −0.02 |

The tolerances are prospective design choices. The screen does not establish a training benefit or authorize retraining.

## Physical companions and opportunities

Compute actual keeper displacement projected onto the contemporaneous incoming direction to the ball, divided by elapsed simulated time. Report time-weighted mean speed, actual ball–keeper distance closure per second, total and longest uninterrupted pursuit at ≥1 m/s, and mean speed while pursuing among encounters with pursuit. Retreat duration sums intervals with negative projected keeper speed. Wall occupancy is the fraction of possession time spent on a keeper limit. In the frozen linear-segment model a segment lying on one boundary for its full duration contributes positive wall time. Arrival at a wall at a single instant contributes zero.

Report full-encounter fractions of commands with any Box component ≥0.99 in absolute value, radial norm above one, and requested acceleration at or above the free acceleration cap. Report mean free acceleration magnitude after capping. Wall reaction can change outgoing velocity separately. Store actual keeper position and velocity at the incoming release decision, release counts, phase and fractional event times. Encounters ending in pre-shot contact have missing release landmarks. Release-state and sustained-speed summaries use their explicit conditional denominators. Report every terminal outcome, interception incidence and unconditional prevention over all assigned encounters.

A Rush interception witnesses feasibility on that start. If Rush releases, apply R1-A's possession bounds to the complete exogenous pre-release ball path from rest with the frozen actuator, wall and reach constants. Report feasible, impossible or unresolved using the registered R1 tolerances. A Rush miss alone establishes no upper limit on policy performance. Report interception utilization and gap for both the Rush-interceptable subset and independently reference-feasible subset, with fixture-specific arm means and the number of included starts. Empty subsets have no rate. These are descriptive complements to the all-assigned primary.

## Custody, resource envelope and stop conditions

One serial CPU worker, one Torch intra-op and inter-op thread and single-thread BLAS settings. Allow 1,800 s for the scientific execution after imports and preflight, 512 MiB for raw JSONL trace data, and at least 1 GiB free at entry. A 2 GiB working-memory allowance is proposed for the runtime and bootstrap. Memory and sustained empirical throughput remain estimates. Stop on resource failure, nonfinite data, truncation, horizon or census violation, identity drift, mismatched reset, event, trace or paired inputs, or a policy interception contradicting a certified impossibility.

Create the C3-only artifact directory exclusively. Save release identity, fixture tensors and digests, per-encounter headers, both endpoint states for every interval, actual innovation and residual, latent parameters, submitted and projected commands, planned keeper endpoint, phase, event fraction and outcome. Read back each ledger, validate continuity, counters, geometry and noise, then rehash all encounter files at closure. Publish outcome summaries only for a complete fixed census. Exceptions retain counts and partial files. Abrupt termination may leave the active encounter incomplete and the stop receipt missing. Preserve those files and reconcile possible unlogged work before any further allocation. No automatic retries.

The bounded synthetic checks use artificial states, noise arrays and separate test-only seeds. They exercise the same policy sampling, physics-step tracing, event checks, paired reduction and bootstrap code. They cannot estimate a C3 physical effect, empirical runtime, opportunity prevalence, or generalization to training or historical keepers.
