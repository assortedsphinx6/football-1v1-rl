# Stochastic shot accuracy v1

**Mechanical validation passed. The empirical positioning question is open.** On a constructed release 10 m from the goal, an intended endpoint of +3.40 m and a +6° error send the ball to +4.616 m, outside the +3.66 m post. A keeper placed on that path earns the original +1 contact reward. Replaying the identical released ball without contact produces a miss. This fixture illustrates why the pilot must distinguish a contact from a goal saved.

**Release request.** Approve one serial, heuristic-only pilot on the 640 physical starts below after the independent SAC job finishes and the owner confirms the proposed IDs against private reservations. The request covers 4,608 encounters, at most 737,280 simulator steps and 30 minutes. The sole primary contrast is the change in adaptive Rush-minus-Angle goal prevention from 0° to 4°. Fresh replication, learning and new demonstrations would require separate decisions. [Exact registration](../../configs/shot_accuracy_v1.json) · [Evaluation and analysis](pilot.py)

## What changed at release

The branch starts at frozen commit `27527610ce9f31cf62d5ba95ccd2f526e74a1114`. The optional hook runs after the opponent selects its intended target from the pre-step state. The ordinary environment bypasses the hook. At 0° the research environment records the intended endpoint and returns that same value directly. Both use the original subtraction, normalization and speed multiplication. The installed Gym environment, opponent functions, keeper actuator and policies retain their original definitions. [Release hook](../../src/football_rl/env.py) · [Research environment](../../src/football_rl/shot_accuracy_env.py)

For release position `(x,y)`, depth `d = 25 − x` and intended endpoint `Y*`, compute `θ = atan2(Y* − y, d)`. For σ in {2°, 4°, 8°}, the realized angle is `θ + radians(σ) Z` and the unbounded goal-plane endpoint is `y + d tan(θ + radians(σ) Z)`. The private generator uses NumPy PCG64 seeded with `[physical_id, 0x53415631]`. One uniform variate is inverse-transformed between Φ(−3) and Φ(3). There is one draw per released noisy shot, including a shot that terminates during its release step. An interception before release consumes zero draws. All nonzero scales and keepers share Z on the same ID. Scenario generation and steering retain their original streams. [Shot model](../../src/football_rl/shot_accuracy.py)

The release threshold, one-step dribble bound and field width give `d ≥ 8 − 6 × .05 = 7.7 m` and `|θ| ≤ atan2(12 + 3.4, 7.7) ≈ 63.435°`. The largest perturbation is 24°, so forward velocity stays positive throughout registered support. Near zero error the endpoint shift per radian is `d sec²(θ)`. Truncating the standard normal gives SD ≈ 0.987, so the nominal 4° scale has angular SD ≈ 3.95°. These are consequences of the engineered model.

The designated endpoint in `State.target_y` defines the realized straight line. The frozen `field_crossing` substitutes it only for the forward goal-plane crossing. A sideline can end flight earlier. The existing event comparison gives a legal goal priority on a contact tie within its 10⁻¹² step-fraction tolerance. At a post or sideline exit tie, contact wins. Initial overlap precedes the release decision. Actual contact, boundary or horizon determines the terminal position and time. [Crossing and contact rules](../../src/football_rl/geometry.py)

The terminal research record retains the pre-release clock, origin, keeper position and velocity, intended and realized plane ordinates, Z, actual shot velocity, outcome, reward and event fraction. The two directions can be recovered from the origin and ordinates. The keeper acts on the frozen 14-float observation. Its release-step action has already been chosen when execution error is drawn. A surviving keeper first observes the new velocity on its next action.

## Counting prevention

| Terminal category | Base outcome and reward | Interpretation |
| --- | --- | --- |
| I, pre-release interception | interception, +1 | The ball was still attached. No realized shot exists. |
| S, on-target save | save, +1 | Contacted a released ray aimed strictly inside both posts. |
| C, off-target contact | save, +1 | Contacted a released ray aimed at a post or outside. |
| M, natural miss | miss, +1 | The ball reached a non-goal boundary without contact. |
| G, goal | goal, −1 | The ball crossed strictly inside the goal. |
| T, technical truncation | truncated, 0 | Unresolved at the horizon. Retain release status and report separately. |

For **every assigned start** in a cell, report the six counts, releases, on-target releases and raw mean reward. Confirmed all-assigned prevention is `(I+S+C+M)/N`. Frozen resolved prevention uses `N−T` and gives resolved mean reward `2 × prevention − 1`. Active defense is `(I+S)/N`. The conditional measures are on-target fraction among releases, `S/(S+G)` among resolved on-target shots, and both `S` and `S+C` divided by all resolved shots. Use JSON null for empty denominators. Conditional rates describe groups selected by reaching release and by realized aim.

For **each actual release**, propagate the ball from its exact origin, clock and actual velocity through the original per-frame boundary tests and horizon with contact removed. Store the first unimpeded outcome, time and point. A contacted release counts as a shot-fixed goal saved only when this replay scores. Off-target contacts and natural misses add zero to that count. The value for an intercepted encounter is undefined. Giving an interception a value of one in active defense describes the action and does not identify what that attacker would have done.

The **whole-encounter reference** uses a stationary, contact-disabled keeper. Direct and dribbling opponents never consult the keeper, so this yields their empty-goal trajectories even on starts a live keeper intercepts. Adaptive aim reads keeper position. Its reference therefore has a stationary ghost at (23.5, 0) that can change the chosen corner. A genuinely empty adaptive goal would need an additional aim rule for a missing keeper.

## Paired pilot registration

All intervals are half open. Use the frozen pitch in `configs/m3_official.json`, the unmodified Rush and Angle heuristics, and the stationary contact-disabled reference in every listed cell. Each physical ID belongs to one opponent. Every within-opponent comparison pairs the same exact starts and standardized error across arms when a shot exists.

| Opponent and purpose | Physical IDs | Starts | Scales | Encounters |
| --- | --- | ---: | --- | ---: |
| Adaptive, primary | [1890100000, 1890100512) | 512 | 0°, 4° | 3,072 |
| Adaptive, additional sensitivity | First 128 of those same IDs | 128 | 2°, 8° | 768 |
| Direct, fixed-aim control | [1890101000, 1890101064) | 64 | 0°, 4° | 384 |
| Dribbling, steering control | [1890102000, 1890102064) | 64 | 0°, 4° | 384 |

For adaptive start *i*, let Y be the indicator of confirmed prevention. Compute `qᵢ = (Yᵢ,Rush,4 − Yᵢ,Angle,4) − (Yᵢ,Rush,0 − Yᵢ,Angle,0)`. The primary estimate is 100 times the mean of the 512 q values, in percentage points. Report both keeper rates in each condition, the signed estimate, all five possible per-ID effect counts and a paired 95% percentile interval. Resample 512 **whole IDs** with replacement 20,000 times using PCG64 seed 1890200001 and linear percentiles at 2.5 and 97.5. Rows from the same physical start stay together.

Use ±5 pp as the practical reference. Report whether the interval lies on one material side, lies inside the band or crosses a boundary. Flag constant samples and degenerate bootstrap intervals. For any truncation, also give the extrema of the interaction under all binary resolutions of truncated cells. The primary indicator counts only confirmed prevention. An incomplete assignment set yields no estimate. No ranking reversal is required. As a precision illustration, an ID-effect SD of 0.5 would give an approximate 95% half-width of 4.3 pp at N=512. An SD of 1 would give 8.7 pp. Precision depends on the actual paired discrepancies.

Report the 2°/4°/8° interactions versus 0° together on the same prespecified 128-ID adaptive subset, and the 4° contrasts in the two control strata. These are descriptive comparisons with the same paired procedure. Only the full 512-ID adaptive 4° contrast is primary. Retain all outcomes and all arms. The 128-ID subset limits the cost of checking scale response. The 64-ID controls check whether a pattern also appears without keeper-dependent aim. The pilot covers neither learned policies nor a fresh confirmatory allocation.

**Resources and integrity.** Iterate in registration order using one process and one numerical thread. Limit each encounter to 160 steps, terminal JSONL to 32 MiB and the empirical worker to 1,800 seconds, including readback and analysis. Ball-only counterfactual arithmetic creates no additional environment transitions. Write into a new exclusive `artifacts/shot_accuracy_v1` directory. Preserve partial output on failure, with zero retries or replacement starts. Read the saved rows back before reporting, require the complete unique assignment set, check per-ID draws and within-policy release prefixes, and reconcile uncontacted shots to their fixed-shot replay.

Mechanical IDs occupy [1890000000, 1890004096). The fixture interval, three pilot intervals and bootstrap seed had zero overlaps with 24 published prior ranges and 19 individual seeds in the allocation inventory, including the separate SAC registration. The pinned checklist also lists the Feint, C3 and proposed R1-B ranges. The owner can confirm any unreported reservations when granting empirical release. [Allocation inventory](https://github.com/assortedsphinx6/football-1v1-rl/blob/3bbfe5b607e5d70652565d91a4fd9a86f9e62777/results/m3_failure_modes/demo_init_sac/allocations.json) · [Owner checklist](https://github.com/assortedsphinx6/football-1v1-rl/blob/dd9e35a762ef46f5f6aaa48a1088b165de3ec6e7/TODO.md)

## Mechanical evidence and reproduction

**52 checks passed in 3.06 s** on Python 3.11.4, NumPy 2.2.6, Gymnasium 1.2.2 and pytest 8.4.2. The 38 extension cases cover complete trajectories, exact zero-scale parity with the independently loaded frozen Git object, common draws, repeatability, direction and speed, straight flight, mirrors with reflected Z, strict post equality and adjacent representable endpoints, goal/exit/contact ties, fractional terminals, horizon priority, pre-release interceptions, and shot-fixed versus whole-encounter references. Ten existing swept-disc geometry cases also passed. Four reporting tests check the registration, denominators, signed pairing, truncation bounds, incomplete or duplicate assignments and exclusive output on a manufactured one-step environment. The distribution check uses 4,096 fixture-only random draws and zero environment steps. No pilot ID was reset. [Mechanics tests](../../tests/test_shot_accuracy.py) · [Reporting tests](../../tests/test_shot_accuracy_pilot.py)

Run from the branch root with the repository's pinned Python environment. The parity test reads the baseline commit from local Git history. The second command prints the registration.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src
python -m pytest -q -p no:cacheprovider tests/test_shot_accuracy.py tests/test_shot_accuracy_pilot.py tests/test_geometry.py::test_swept_disc
python results/shot_accuracy_v1/pilot.py
```

The local invocation used the sibling baseline checkout's `.venv/bin/python` as the interpreter and this worktree's `src` as the package. The future empirical command adds `--execute-approved-pilot` to the second command on macOS. The only runner-output exercise here substituted a fake environment and wrote to pytest temporary storage. The full historical suite includes training and bank-based evaluations and was outside this validation.

## Interpretation and subsequent experiment

The prior R1-A readback classified 295 of 461 conceded encounters as already unavoidable from the first observed flight state and found a constructive alternative in 92. Those observations concern other policies and a different population. They motivate recording release position and momentum because Rush and Angle use the same flight controller after the information delay. Their earlier positions can change reachable trajectories and adaptive intended aim. The frozen flight controller forecasts to the goal plane, even for a ray that may leave at a sideline. [R1-A reachability handoff](https://github.com/assortedsphinx6/football-1v1-rl/blob/4d836db143dc84a3138cc18092de832a9984b87e/results/m3_failure_modes/fresh_batch/r1a/HANDOFF.md) · [Frozen keeper implementations](../../src/football_rl/evaluation.py)

The owner’s summary of the prior accuracy research reports 59 provider-defined on-target shots and 19 goals among 90 eligible football attempts, with 13 in the central lane. Intended aim is unobserved, vertical misses are possible, and contact can censor endpoints. Controlled kicking experiments found that error depends on technique and speed. A separate trajectory study modeled two-dimensional placement using mixtures and controlled-kick data. Those findings motivate allowing execution error. They do not supply a calibrated planar open-play σ. The choice of 4°, symmetric truncation and independence from speed, foot and pressure are simulation assumptions. The shared report URLs returned preview pages here, so the design inputs were checked against the pinned owner summary, the R1-A handoff and the primary papers. [Owner research summary](https://github.com/assortedsphinx6/football-1v1-rl/blob/dd9e35a762ef46f5f6aaa48a1088b165de3ec6e7/TODO.md#p1-shot-accuracy-v1--separate-strategic-extension-a12a14a17a24a26-h6h7h9h10h11) · [Hunter et al.](https://pubmed.ncbi.nlm.nih.gov/29580692/) · [Baron et al.](https://doi.org/10.1515/jqas-2022-0107)

With mandatory release depth and deadline, a keeper holding position cannot induce the attacker to shoot from farther away. Noise could increase, reduce or preserve the Rush advantage through aim, natural misses and the ability to intercept a changed trajectory. A later, separately controlled 2×2 experiment could cross fixed versus pressure-triggered early release with 0° versus 4° error. For example, an attacker could advance its release when pre-step separation and closing speed imply contact within 0.5 s, retaining the mandatory threshold as a fallback. Test trigger frequency, changes in depth, and the timing-by-noise interaction on newly registered starts. Earlier release increases the distance over which angle error acts, but can also deny the keeper an interception. Reactive feints and risk-aware target selection would each need their own control.

**Proposed owner checklist update.** Mark the isolated v1 implementation, mechanical tests, shot-fixed accounting and reduced registration complete. Keep the heuristic pilot and strategic follow-up pending empirical authorization.
