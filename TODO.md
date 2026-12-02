# Project TODO — The Art of the Finish

**Updated December 2, 2026 | Presentation December 7, 2026**

Single shared task tracker for humans and coding agents. [PROJECT_SCOPE.md](PROJECT_SCOPE.md) remains the binding contract; [research notes](docs/RESEARCH_NOTES.md) explain decisions. This tracker does not authorize scope expansion. Owner (@assortedsphinx6) alone maintains this file; teammates/agents report proposed updates with evidence. Update checkboxes only when there is evidence (commit, test output, executed notebook, result table or documented decision); mark deferred work explicitly, never as completed. Assign owners with the group; do not invent assignments. Keep detailed technical findings in existing notebooks and source documentation, not new scratch documents.

## Completed setup
- [x] Create private GitHub repository, shared scope and coding-agent instructions.
- [x] Invite teammates (acceptance not independently verified).
- [x] Audit pinned IIT Kanpur reference and record probes in docs/REPLICATION_AUDIT.md.
- [x] Complete web-assisted design review and consolidate research notes.
- [x] Approve staged enhanced 2D ground-shot direction; freeze scope breadth.

## M0/M1 — First complete, demonstrable prototype (accepted and integrated)
- [x] Synchronize local audit branch with latest main without losing uncommitted work or creating duplicate audit files.
- [ ] Agree workstream owners; use shared package and notebook sequence.
- [x] Create local isolated Python environment, install and record tested dependency pins and reproducible commands.
- [x] Independently implement minimal reference dynamics; reproduce step 88 stationary save, step 90 goal and simultaneous goal/contact fixture, acceleration/reversal tests.
- [x] Execute 00_reference.ipynb with explanations, actual fixtures and trajectory plots.
- [x] Implement enhanced ground-shot encounter: randomized reset, direct dribble, one shot, two-dimensional keeper, finite goal, swept collision and chronological terminal events.
- [x] Validate action/observation contract, seed replay, symmetry, bounds, speed/acceleration, shot release, contact, goal/miss, horizon, and rendering parity; run Gymnasium/SB3 checkers.
- [x] Implement stationary/random/greedy baselines and empty-goal sanity check; inspect actual outcomes for trivial strategies or broken geometry.
- [x] Provide a clear football pitch visualization and replay of a complete encounter showing ball, keeper, attacker and terminal outcome. A static trajectory and a lightweight animation/replay in the notebook are sufficient; no separate app or GUI.
- [x] Run short PPO smoke training, save/reload policy and evaluate on independent scenarios; report actual steps, runtime and outcomes, not convergence claims.
- [x] Execute 01_football_end_to_end.ipynb from a fresh kernel with detailed Markdown, real outputs and understandable examples. Demonstrate heuristic and learned policies.
- [x] Coordinator remote code/results review: no critical M1 blockers found; recommend integration.
- [x] Owner accepted M0/M1 on December 1; integrated via [PR #1](https://github.com/assortedsphinx6/football-1v1-rl/pull/1), merge commit `3e30d261a9ac764133319a05e58d63b5bad7c6b4`. Verified all 26 tracked file blobs against expected branch versions, including protected governance and latest TODO. M2 may proceed in coordinated workstreams; full training still gated by calibration/config freeze and timed pilots.


### M1 review findings — December 1, 2026

Evidence: [reviewed commit 210347f](https://github.com/assortedsphinx6/football-1v1-rl/commit/210347fc6393a9a9e3b2c975d54969dddf7f8a45), [episode records](https://github.com/assortedsphinx6/football-1v1-rl/blob/210347fc6393a9a9e3b2c975d54969dddf7f8a45/results/m1_episodes.csv), [run manifest](https://github.com/assortedsphinx6/football-1v1-rl/blob/210347fc6393a9a9e3b2c975d54969dddf7f8a45/results/m1_smoke.json). Reviewed implementation is now integrated in main via PR #1. Coordinator inspected source, test definitions, notebook outputs and independently recalculated all 768 policy–scenario records; all aggregates matched. Codex reported 66 passing tests and fresh-kernel execution of both notebooks; coordinator has not independently rerun them. No critical blocker identified. Owner acceptance and integration completed; no independent rerun of Python tests during merge.

| Keeper | Goals conceded | Shot saves | Pre-shot interceptions | Prevention (128 common scenarios) |
| --- | ---: | ---: | ---: | ---: |
| Stationary | 96 | 32 | 0 | 25.0% |
| Random | 94 | 34 | 0 | 26.6% |
| Greedy | 32 | 75 | 21 | 75.0% |
| PPO smoke | 94 | 34 | 0 | 26.6% |

All 512 evaluation encounters resolved; zero misses/truncations. Empty-goal development control: 64/64 goals. Greedy conditional shot save rate 75/107 = 70.1%. PPO seed 17, 4096 actual transitions, reported 1.442 s CPU training (excludes evaluation), 97 completed training episodes; 45 actions matched after reload. The smoke run validates the pipeline, not convergence or multi-seed performance. Random and PPO had identical totals but different paired outcomes: 24 only PPO, 24 only random, 10 both, 70 neither. No recorded training scenario IDs overlapped development/evaluation IDs.

| Finding | Follow-up / decision |
| --- | --- |
| Direct attacker always aims inside goal; zero misses are structural, not proof of realistic accuracy | Calibration: review target/miss distribution and keep empty-goal sanity fixture valid for the defined opponent |
| Greedy 75% prevention leaves room for improvement but is not an optimality bound | M2: add rush and angle-aware keeper and test for dominant strategies |
| Only direct attacker implemented | M2: add dribbler and predeclared held-out adaptive attacker |
| Physical parameters provisional | Calibration decision before experiment freeze |
| Hidden shot aim/release parameters imply partial observability | Explicitly disclose; no recurrence or extra observation features by default |
| M1 notebook instantiates current PitchConfig defaults and writes fixed m1_* output paths | M2: pin M1 configuration and safeguard historical outputs before changing defaults |
| SAC runtime unmeasured | M2: timed PPO/SAC pilots with evaluation, then choose actual matched budgets |
| Enhanced exact legal-goal/contact tie goes to goal; contact/non-goal-exit tie goes to contact | Coordinator accepts documented tested convention; retain regression tests |
| Replay selected first evaluation scenario in advance and conceded | Preserve honest replay selection; add clearly labeled illustrative successful examples if useful, not as performance evidence |
| Original reference fixtures matched step 88/90; no verified historical SAC score | Do not claim full historical learning replication |


**M1 exit:** A working, explainable, end-to-end demo suitable for showing someone the simulator and initial learning pipeline, not yet the finished research presentation or evidence of converged learning.

## Parameter calibration — parallel task, BEFORE M2 official configuration freeze
**Intent:** attempt credible empirical calibration where data are readily available; numerical sanity checks and justified final values are required even if empirical calibration is infeasible. Do not block M1 or tune against held-out opponents. Use one optional 05_data_calibration.ipynb, keep raw data ignored, cite source/version/license and record sample sizes, missingness, units, filtering, limitations, plots and any resulting parameter changes. No separate data pipeline unless essential. Decide before official training whether to adopt calibrated values or retain documented engineering assumptions.

- [ ] Verify public data download/access, license and attribution: [StatsBomb](https://github.com/hudl/open-data), [Metrica](https://github.com/metrica-sports/sample-data); SkillCorner only if needed.
- [ ] Count usable 1v1 shot events, missing freeze frames and available shot/keeper locations. Check attacking direction, pitch coordinate conversion to meters, sample selection and representativeness.
- [ ] Estimate shot distance, lateral position, shooting angle and shot-end location distributions; distinguish shot-time snapshots from dribble starting positions. Do not infer one from the other without supporting tracking.
- [ ] Estimate goalkeeper position/depth and lateral offset at shot time; use tracking before shots if available for initial position. Do not conflate shot-time and reset distributions.
- [ ] Estimate attacker approach/dribbling speeds and keeper speeds from suitable time-stamped tracking; handle smoothing, missing frames, outliers and sample selection. Estimate acceleration only if temporal resolution and noise allow.
- [ ] Investigate ground-shot speed using time-resolved ball tracking with verified units/timestamps and enough usable shots. If inadequate, retain a labeled literature-informed or provisional range.
- [ ] Review effective keeper reach/interception radius and movement bounds against available evidence and geometry. A circular effective reach is a model assumption, not measured anatomical radius.
- [ ] Validate pitch segment dimensions, official goal width, simulation step, dribble deadline and safety horizon; numerical sensitivity/geometry checks rather than pretending these are fitted athlete parameters.
- [ ] Review shot timing/release distance, aim distribution and miss assumptions; use data where support exists, otherwise label policy design choices. M1 direct attacker always aims on target: zero misses are expected. If adding off-target shots, distinguish attacker error from actual goalkeeper saves and adapt empty-goal checks to known on-target fixtures.
- [ ] Compare every proposed parameter against scope defaults; record source, method, sample count, evidence strength, chosen value/range and justification. Document any unsupported parameters explicitly. Do not claim empirical calibration merely because data were downloaded.
- [ ] Run development-only baseline sanity and sensitivity checks with proposed final parameters; inspect rushing, angle coverage, interception vs goal/miss, and timestep sensitivity. Do not choose parameters to force RL to win.
- [ ] Coordinator approves final values/config before full training; freeze once for both PPO/SAC and offline comparisons. If calibration cannot finish in time, record why, retain validated assumptions and defer the remainder. Any later change requires a new version and separate runs.

### Parameter inventory to resolve
| Parameter | Current scope v3 default | Evidence/validation target |
| --- | --- | --- |
| Goal width | 7.32 m | Official IFAB dimension; already sourced, verify simulator geometry |
| Modeled pitch | 25 x 24 m | Modeling choice, document boundaries |
| Attacker start | 14–20 m from goal; y ±5 m | Tracking before encounter; do not substitute shot locations |
| Keeper start | (23.5,0), at rest | Pre-encounter tracking, otherwise declared reset simplification |
| Keeper movement bounds | x [13,24.5], y ±12 m | Geometric/game-design validation |
| Dribble speed | 3–6 m/s | Tracking speed distribution |
| Keeper speed | 4.5 m/s max | Tracking speed distribution and limits |
| Keeper acceleration | 8 m/s² max | Tracking/literature only if reliable, otherwise assumption |
| Effective reach | 0.7 m | Geometry/literature-informed sensitivity, not direct fit |
| Ground shot speed | 15–25 m/s | Time-resolved ball tracking or credible literature |
| Release distance | 8–12 m | Shot events, conditional on encounter definition |
| Shot target | y ±3.4 m | Shot end locations and goal-plane mapping where supported |
| dt | 0.05 s | Numerical accuracy and swept-collision tests |
| Dribble/total horizon | 5 s / 8 s | Termination/flight-time validation |

Reaction delay, dive reach/commitment/recovery and vertical ball parameters are **deferred**, not current calibration tasks. If any are later approved, define and validate them before training that environment variant.


### December 2 independent research reconciliation (provisional)

Owner supplied an independent literature/data-access report. It recommends largely retaining provisional parameters, with highest-priority empirical work on one-on-one shot release geometry, outcome and keeper release positions. Raw dataset downloads and execution were blocked in that research environment; no project-specific sample counts or fitted distributions exist yet. The supplied report references an unexecuted extraction notebook; obtain the actual file from its author before reuse. Do not mark empirical tasks complete from literature alone. Verify primary sources, license/attribution and version before presentation.

- [ ] Execute bounded StatsBomb analysis on a predeclared competition/season sample, version the input snapshot, audit matches/shots/one-on-one annotation and freeze-frame missingness. Separate open-play footed/ground-relevant subsets and document uncertain height/technique rather than treating all shots as ground shots. Compute longitudinal goal-line depth (the simulator release threshold), radial distance and lateral position separately. Stratify endpoints by outcome; do not equate saved/blocked endpoints with intended aim or observed miss rates with a latent unforced-miss probability. Shot-only data exclude pre-shot interceptions and are conditional on release; do not fit all reset scenarios or prevention rates to them.
- [ ] If practical, run a small Metrica movement sanity check; report eligible sequences, smoothing sensitivity and failure to identify onset if applicable. Do not expand into large tracking pipelines. If data unavailable/insufficient, document fallback rather than delay official training.
- [ ] Reconcile literature-informed speed scales with actual evidence; 4.5 m/s keeper cap, 8 m/s² acceleration, 0.7 m effective reach and initial conditions remain model choices, not measured constants. Preserve 7.32 m goal width; no broader mechanics. Compare recommended values independently of learner scores.

## M2 — Main experiment readiness (implementation reviewed; integration/configuration freeze pending)

Completed implementation items below are supported by the review branch, not yet merged into main. Repeat regression checks after any calibration/reward change.
- [x] Preserve M1 reproducibility: explicitly load its frozen pitch configuration (from the recorded manifest or a versioned config), retain smoke settings and pinned historical commit, and prevent M2 runs from overwriting m1_* records/notebooks or checkpoint paths. Use explicit run IDs/config IDs for new experiments. Verify the old notebook still works or document replaying the pinned commit if interfaces change.
- [x] Treat the already inspected M1 development/evaluation banks (IDs 1000–1063 and 10000–10127) as development evidence, not untouched final test data. Allocate fresh disjoint training, validation, final in-distribution and held-out scenario banks; predeclare opponent mixture/IDs and confirm no overlap in manifests. Keep evaluation policy RNG separate from scenario RNG.
- [x] Document partial observability (hidden release distance, shot speed/target and later attacker parameters) and confirm every learned/heuristic policy sees only permitted observation information, not scenario IDs or future actions. Preserve the 14-field interface unless owner approves a change.
- [x] Rerun regression suite and both environment checkers after opponent/config changes. Check calibrated parameter bounds, valid observations, no unintended dribble/shot exits or unresolved horizons, and the accepted simultaneous-event tie rules; inspect baseline rollouts before pilots.
- [ ] Have at least one teammate reproduce the setup and tests from a clean checkout if feasible; record platform/dependency differences rather than assuming portability.
- [x] Implement agreed bounded dribbling training attacker and independently specified held-out adaptive attacker (no future-action knowledge).
- [x] Implement rush and angle-aware baselines using same observation/action limits; inspect for dominant strategies.
- [ ] Complete calibration decision above (empirical or documented fallback); freeze shared dynamics, observation/action/reward, training mixture, scenario banks and config IDs.
- [x] Run comparable timed PPO and SAC pilots including evaluation; check reward learning, optimization stability, actual transition throughput and projected wall time across available machines.
- [ ] Choose a meaningful common training budget (target 200k transitions per algorithm per seed if affordable; 3 seeds), rollout-compatible checkpoints and evaluation episode counts. Record PPO actual rollout multiples and SAC actual environment steps, gradient update counts/settings and wall time; count evaluation separately. Log why if lower/higher; smoke test is not full training.
- [ ] Review pilot, verify no held-out tuning and authorize official runs.

### M2 review and learning diagnostics — December 2, 2026

Evidence: [readiness commit 60281b8](https://github.com/assortedsphinx6/football-1v1-rl/commit/60281b8347f10ee74b2778de6ee9de7efcbe850d), [diagnostic commit 6dfec52](https://github.com/assortedsphinx6/football-1v1-rl/commit/6dfec52abb89f34f4f615ae59a498b58431b3a21), [executed notebook](https://github.com/assortedsphinx6/football-1v1-rl/blob/6dfec52abb89f34f4f615ae59a498b58431b3a21/notebooks/02_online_learning.ipynb), [diagnostic manifest](https://github.com/assortedsphinx6/football-1v1-rl/blob/6dfec52abb89f34f4f615ae59a498b58431b3a21/results/m2_diagnostic_runs.json), [behavior report](https://github.com/assortedsphinx6/football-1v1-rl/blob/6dfec52abb89f34f4f615ae59a498b58431b3a21/results/m2_diagnostic_behavior.json). Coordinator independently reconciled 3,182 readiness records and 14,108 diagnostic records, including budgets, outcomes, bank membership and both extended seed-17 prefixes. Codex reported 87 passing tests and fresh-kernel execution; coordinator reviewed code and evidence but did not rerun Python or load local checkpoints. Three attackers implemented: direct and dribbling train; adaptive uses direct movement with current-keeper-dependent target and is held out. Five baselines; greedy 81%, rush 75%, angle 56%, stationary 35%, random 29% on common 100 development scenarios. M1 archived outputs preserved. No recorded final/held-out usage.

| Budget | Seed | PPO prevention | SAC prevention |
| --- | ---: | ---: | ---: |
| 20,480 | 17 | 22% | 1% |
| 20,480 | 23 | 27% | 31% |
| 20,480 | 41 | 40% | 18% |
| 102,400 | 17 | 1% | 70% |

No pre-shot interceptions across 2,715 completed short-pilot training episodes. Extended seed-17 SAC first training interception at transition 34,835; 135 total training interceptions, final 52 saves + 18 interceptions per 100 development encounters, approach speed +3.29 m/s versus −0.44 in short pilot. PPO retreats to goal-side wall, final training window raw Gaussian Box clipping 99.6% and advantage SD 0.024 versus 0.344 at short pilot endpoint; critic explained variance high despite poor policy. These are observed associations, not isolated causal effects. Stochastic evaluation did not rescue failing checkpoints; SAC recovered at lower temperature; observed discounted ranking agreed with unshaped prevention, changing gamma remains untested. No interface/buffer defect found in audit. Preserve all failures; no algorithm ranking from one long seed.

### Owner-approved bounded follow-up (development-only, December 2)
- [ ] Replicate matched sparse PPO/SAC at 102,400 actual transitions, policy seed 23, scenario stream 27184; retain provisional pitch, original hyperparameters and development bank. Reproduce existing short prefixes. Do not change physics, reward or optimizer in this control.
- [ ] Sandbox matched PPO/SAC potential shaping at the same 102,400 steps and paired seeds/configuration, using only the training reward wrapper: Phi = -min(ball–keeper distance in metres / 25, 1), r' = r + 0.99 Phi(next) - Phi(current). True terminal potential zero; preserve correct timeout bootstrapping with actual final observation and nonzero potential on technical truncation (report any). Test telescoping, reset, dynamics/observation/base-outcome parity and wrapped buffer rewards. Log base and shaped reward separately; evaluate all policies on original unshaped outcomes. Cite Ng, Harada & Russell (1999), https://wordpress.andrewng.org/index.php/publication/policy-invariance-under-reward-transformations-theory-and-application-to-reward-shaping/ . Shaping preserves discounted return ordering under stated conditions, not learning dynamics or necessarily the undiscounted prevention objective. This is a sandbox, not official adoption. One seed per condition limits inference.
- [ ] Record proposed reward asymmetry (+1 save, larger negative goal) as untested alternative, not part of this sandbox. Do not combine with shaping or tune multiple variants. At gamma=1 with resolved binary outcomes it is an affine objective change, while discounting/entropy/optimization can matter.
- [ ] Review new diagnostics, integrate M2 after owner approval, record final verified main SHA, then transfer to Master Coordinator 02 with current decisions, pending calibration and official freeze gates. Do not run official experiments until explicitly approved. Candidate budget 204,800 actual steps/method/seed (0/1/2); provisional, not frozen.

## M3 — Substantive training and evaluation
- [ ] Train PPO and SAC on enhanced environment using matched actual interaction budgets, ideally seeds 0/1/2. Use available teammate compute if helpful; same config and compatible dependency versions.
- [ ] Save checkpoints and compact reproducible logs; report learning curves, wall time and across-seed variation; retain failures.
- [ ] Evaluate frozen final policies and strong heuristics against common independent in-distribution and held-out scenarios; record goals, saves, interceptions, misses, truncations and goal-prevention rates.
- [ ] Execute 02_online_learning.ipynb and 03_evaluation.ipynb; reproduce figures from actual records.
- [ ] Optional only if capacity remains: train original IITK environment more extensively for a separate replication comparison, with separate settings/results and explicit differences. Reference fixtures/heuristic validation are required; full duplicate multi-seed training is not. Main enhanced-environment training is a core deliverable, not optional.

## M4 — Conditional extensions
- [ ] By Dec 4, decide whether BC/IQL can be completed without sacrificing M3.
- [ ] If approved, freeze and hash same mixed-quality simulated demonstrations; episode-based split and recorded provenance. Record the actual Box action submitted to the environment consistently for BC/IQL (not a mixture of raw unclipped network output and effective norm-capped velocity); document the deterministic action transform and terminal/truncation fields.
- [ ] Train continuous BC and true IQL offline (no simulator interactions during optimization); evaluate afterward on common scenarios and compare with dataset behavior.
- [ ] Execute 04_offline_learning.ipynb or document why E3 was deferred.
- [ ] Diving, defenders, vertical shots: explicitly deferred unless core results are complete, time permits and new scope is approved. Do not change the trained environment in place.

## Presentation and repository finish
- [ ] Dec 5: freeze verified results/configs; assemble learning curves, opponent comparison, terminal outcome breakdown, short demo and limitations.
- [ ] Verify all reported numbers against logs, actual commands, provenance and sources; distinguish reference, enhanced model, empirical calibration and synthetic experience.
- [ ] Dec 6: rehearse 10-minute talk and 5-minute Q&A; all teammates participate.
- [ ] Dec 7: present and send slides per course guidance.
- [ ] After core work: clean repository for human readers, retain detailed reproducibility and agent instructions, remove scratch files; check teammate credit and licensing before making public.
