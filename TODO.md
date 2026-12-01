# Project TODO — The Art of the Finish

**Updated December 1, 2026 | Presentation December 7, 2026**

Single shared task tracker for humans and coding agents. [PROJECT_SCOPE.md](PROJECT_SCOPE.md) remains the binding contract; [research notes](docs/RESEARCH_NOTES.md) explain decisions. This tracker does not authorize scope expansion. Update checkboxes only when there is evidence (commit, test output, executed notebook, result table or documented decision); mark deferred work explicitly, never as completed. Assign owners with the group; do not invent assignments. Keep detailed technical findings in existing notebooks and source documentation, not new scratch documents.

## Completed setup
- [x] Create private GitHub repository, shared scope and coding-agent instructions.
- [x] Invite teammates (acceptance not independently verified).
- [x] Audit pinned IIT Kanpur reference and record probes in docs/REPLICATION_AUDIT.md.
- [x] Complete web-assisted design review and consolidate research notes.
- [x] Approve staged enhanced 2D ground-shot direction; freeze scope breadth.

## M0/M1 — First complete, demonstrable prototype (current gate)
- [ ] Synchronize local audit branch with latest main without losing uncommitted work or creating duplicate audit files.
- [ ] Agree workstream owners; use shared package and notebook sequence.
- [ ] Create local isolated Python environment, install and record tested dependency pins and reproducible commands.
- [ ] Independently implement minimal reference dynamics; reproduce step 88 stationary save, step 90 goal and simultaneous goal/contact fixture, acceleration/reversal tests.
- [ ] Execute 00_reference.ipynb with explanations, actual fixtures and trajectory plots.
- [ ] Implement enhanced ground-shot encounter: randomized reset, direct dribble, one shot, two-dimensional keeper, finite goal, swept collision and chronological terminal events.
- [ ] Validate action/observation contract, seed replay, symmetry, bounds, speed/acceleration, shot release, contact, goal/miss, horizon, and rendering parity; run Gymnasium/SB3 checkers.
- [ ] Implement stationary/random/greedy baselines and empty-goal sanity check; inspect actual outcomes for trivial strategies or broken geometry.
- [ ] Provide a clear football pitch visualization and replay of a complete encounter showing ball, keeper, attacker and terminal outcome. A static trajectory and a lightweight animation/replay in the notebook are sufficient; no separate app or GUI.
- [ ] Run short PPO smoke training, save/reload policy and evaluate on independent scenarios; report actual steps, runtime and outcomes, not convergence claims.
- [ ] Execute 01_football_end_to_end.ipynb from a fresh kernel with detailed Markdown, real outputs and understandable examples. Demonstrate heuristic and learned policies.
- [ ] Review complete prototype with coordinator/group; record tests, limitations and acceptance before M2.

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
- [ ] Review shot timing/release distance, aim distribution and miss assumptions; use data where support exists, otherwise label policy design choices.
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

## M2 — Main experiment readiness
- [ ] Implement agreed bounded dribbling training attacker and independently specified held-out adaptive attacker (no future-action knowledge).
- [ ] Implement rush and angle-aware baselines using same observation/action limits; inspect for dominant strategies.
- [ ] Complete calibration decision above (empirical or documented fallback); freeze shared dynamics, observation/action/reward, training mixture, scenario banks and config IDs.
- [ ] Run comparable timed PPO and SAC pilots including evaluation; check reward learning, optimization stability, actual transition throughput and projected wall time across available machines.
- [ ] Choose a meaningful common training budget (target 200k transitions per algorithm per seed if affordable; 3 seeds), rollout-compatible checkpoints and evaluation episode counts. Log why if lower/higher; smoke test is not full training.
- [ ] Review pilot, verify no held-out tuning and authorize official runs.

## M3 — Substantive training and evaluation
- [ ] Train PPO and SAC on enhanced environment using matched actual interaction budgets, ideally seeds 0/1/2. Use available teammate compute if helpful; same config and compatible dependency versions.
- [ ] Save checkpoints and compact reproducible logs; report learning curves, wall time and across-seed variation; retain failures.
- [ ] Evaluate frozen final policies and strong heuristics against common independent in-distribution and held-out scenarios; record goals, saves, interceptions, misses, truncations and goal-prevention rates.
- [ ] Execute 02_online_learning.ipynb and 03_evaluation.ipynb; reproduce figures from actual records.
- [ ] Optional only if capacity remains: train original IITK environment more extensively for a separate replication comparison, with separate settings/results and explicit differences. Reference fixtures/heuristic validation are required; full duplicate multi-seed training is not. Main enhanced-environment training is a core deliverable, not optional.

## M4 — Conditional extensions
- [ ] By Dec 4, decide whether BC/IQL can be completed without sacrificing M3.
- [ ] If approved, freeze and hash same mixed-quality simulated demonstrations; episode-based split and recorded provenance.
- [ ] Train continuous BC and true IQL offline (no simulator interactions during optimization); evaluate afterward on common scenarios and compare with dataset behavior.
- [ ] Execute 04_offline_learning.ipynb or document why E3 was deferred.
- [ ] Diving, defenders, vertical shots: explicitly deferred unless core results are complete, time permits and new scope is approved. Do not change the trained environment in place.

## Presentation and repository finish
- [ ] Dec 5: freeze verified results/configs; assemble learning curves, opponent comparison, terminal outcome breakdown, short demo and limitations.
- [ ] Verify all reported numbers against logs, actual commands, provenance and sources; distinguish reference, enhanced model, empirical calibration and synthetic experience.
- [ ] Dec 6: rehearse 10-minute talk and 5-minute Q&A; all teammates participate.
- [ ] Dec 7: present and send slides per course guidance.
- [ ] After core work: clean repository for human readers, retain detailed reproducibility and agent instructions, remove scratch files; check teammate credit and licensing before making public.
