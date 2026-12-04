# The Art of the Finish
## Project scope and shared implementation contract

**FINM 33165 — Deep Reinforcement Learning, University of Chicago**  
**Instructor:** Professor Niels Nygaard  
**Presentation:** December 7, 2026, 3 PM; 10 minutes + 5 minutes Q&A  
**Version 3.1 — December 3, 2026 (documentation reconciliation; v3.0 scientific scope unchanged)**  
**Status:** M0/M1/M2 accepted and integrated December 3 at `3b813953ae37b1a74d0754a6c243dd03eb230903` (training merge `da32877`; 105/105 tracked blobs/modes verified). Owner approved unchanged physical parameters, B3 PPO with GAE .95, existing sparse SAC, common sparse reward/gamma .99, and closure of exploratory tuning. Calibration limitations remain documented. Coordinator 02 completed preflight review; owner accepted integration, froze [m3-official-v1](configs/m3_official.json) and authorized exactly six official training runs on December 3 (204,800 actual transitions per algorithm/seed; policy seeds 0/1/2 paired with streams 38101/38102/38103). All six official runs completed and evidence accepted by Coordinator 02 and owner on December 3; reviewed results commit `0b313d936c8e4bb6752ef1d50a9a0fbfec022e84`. Official M3 training and the single authorized final evaluation are complete. Coordinator 02 independently reconciled 16,500 encounters, 691,717 simulator steps, 44 outcome summaries and 132 paired-scenario intervals. Main fast-forwarded to the exact reviewed final evidence commit `0e999d2a32dafa14711877ac003fccd63ddfaa60`. The authorization for reserved access has been consumed. Further reserved access requires new owner approval. Coordinator 02 accepted the code and saved outputs of both official notebooks at `dba3a26d2de9ffe69678946cc087b7ded5d97e35`. M3 is accepted and integrated into main. M0–M4 are accepted and integrated. All original training, demonstration collection and evaluation authorizations have been consumed. The frozen scientific checkpoint is `27527610ce9f31cf62d5ba95ccd2f526e74a1114`. Presentation preparation is current; further research requires separate owner approval. [Baseline and evidence](README.md#scientific-baseline--december-4) Environment extensions require separate approval, configuration and independent evaluation. Scientific scope v3.1 unchanged. Approved physical values include modeling assumptions, not all empirical estimates. [TODO.md](TODO.md) is the live status tracker.

This clarifies [Version 3.0](https://github.com/assortedsphinx6/football-1v1-rl/blob/559ddfade2baf4af96c2ec0d018cf6b9c391a83b/PROJECT_SCOPE.md) without changing its physics, objectives, interfaces or mandatory deliverables. This supersedes [Version 2.0](https://github.com/assortedsphinx6/football-1v1-rl/blob/e223553b61aec05ed1e3979ee202efe73789c903/PROJECT_SCOPE.md). Read this file and AGENTS.md before working. [Research notes](docs/RESEARCH_NOTES.md) explain why we changed direction; [reference audit](docs/REPLICATION_AUDIT.md) records historical behavior. In a conflict, this scope governs. Never interpret a research idea in the notes as authorization to implement it.

## 1. Objective and scope freeze

**Can reinforcement learning develop effective goalkeeping strategies in a 1v1 football environment?**

Compare PPO and SAC learning performance against strong heuristics, then test unfamiliar attackers. If feasible, compare behavioral cloning (BC) and implicit Q-learning (IQL) on the same frozen simulated demonstrations. Do not add new algorithms or elaborate research questions.

The IIT Kanpur CS698R Penalty Shot Keeper project is our reference; independently reproduce its core dynamics and terminal fixtures. Our main contribution is a separate, lightweight, football-specific top-down 2D encounter with an attacker, goalkeeper, independent ball, bounded two-dimensional keeper movement and one ground shot. We do not claim to reproduce historical SAC performance. The reference is not a full football simulator; the enhanced environment is our own model, not an exact replica or realistic validated sports simulator.

**Freeze breadth now.** Ground shots, dribbling, bounded keeper motion, finite goal width and one encounter constitute the core. Do not implement dives, defenders, vertical shots, rebounds, full matches, self-play, extra algorithms or fancy physics in the first milestone. Data analysis may independently inform parameters before the official training freeze, but is not a blocker. Do not reopen the broad literature/design investigation without a concrete blocker.

## 2. Incremental milestones and stopping rules

| Gate | Deliverable | Acceptance |
| --- | --- | --- |
| M0 — Reference | Independent minimal reference dynamics and heuristic fixtures | Match the audit's reset, acceleration and step 88/90 terminal probes; record any differences |
| M1 — End-to-end core | Ground-shot environment, direct randomized attacker, simple baselines, trajectory visualization, short PPO smoke run | Correctness tests + Gymnasium/SB3 checkers; train briefly, save/reload, evaluate; notebook executed with actual outputs |
| M2 — Main experiment | Add dribbling training attacker and one held-out adaptive attacker; strong angle-aware/rush baselines; SAC smoke and timed pilots | Freeze configuration, scenario seeds, action/obs/reward contract and affordable matched budgets before full runs |
| M3 — Results | PPO vs SAC, generalization, figures | Three seeds if feasible; common scenarios; verified logs and conclusions |
| M4 — Conditional extensions | Frozen demos, BC and IQL | Offline training never steps env; cut unfinished E3 at Dec 4 gate. Diving/defenders/3D deferred by default |

**M2 integration and experiment freeze are separate gates.** Calibration is a parallel M2 workstream, not an M4 prerequisite or a requirement for external-data training. Attempt a bounded empirical analysis; if infeasible, document the fallback and validate the assumptions before official training. Owner-approved development-only PPO/action-distribution/optimization and reward diagnostics may use the unchanged provisional environment and training/development banks. The completed potential-shaping and IITK-inspired reward investigations remain exploratory; sparse terminal reward and gamma .99 are owner-approved development choices, as are the tested B3 PPO and existing sparse SAC recipes (see TODO.md for exact settings). Sandbox B and independent capacity/symmetry and frozen-policy GAE diagnostics are complete; further exploratory PPO tuning is closed. Preserve existing environment and all five heuristics, including greedy; physical parameters approved unchanged after calibration follow-up. Official configuration freeze and training authorization remain separate. No extra RL training without owner approval. No final/held-out access for tuning. The owner must approve the final physical parameters, policy/optimizer settings, shared reward/discount, budgets and evaluation plan before M3. Do not require PPO to beat a heuristic to proceed.

M0 and M1 form the first bounded implementation task; do not begin full experiments until M1 has been reviewed. M1 is not evidence of convergence. If time becomes tight, prioritize the complete enhanced environment and E1/E2; do not require expensive matched training in the original environment. A short reference learning sanity check is optional. If the enhanced core has an unresolved blocker, use the validated reference as the fallback, with a documented held-out opponent, and disclose the change.

## 3. Reference implementation (M0)

Pinned reference: https://github.com/Exploration-Lab/CS698R-Project-Penalty-Shot-Keeper-6/tree/c70199b72f7ac15f4c0ec2b45b736d41036eb08e . Use the exact mathematical rules in docs/REPLICATION_AUDIT.md: normalized coordinates, start attacker (-0.75,0), keeper (0.75,0), forward speed 1.52/90 per step, one scalar action each, original acceleration/streak update and goal-first terminal ordering. Check strict contact inequalities, leading-edge tolerance, wall reset and reversal. Preserve reference state semantics, document any flattening change (original neural input 47, six scalars retain information). No requirement to reproduce Tianshou training or repair Smurve. Independently implement; no explicit reference license found. Use a small separate reference module, not a second experimental training stack.

## 4. Enhanced football environment (M1)

### 4.1 Initial assumptions and units

Use meters and seconds internally, a top-down pitch segment [0,25] x [-12,12], attacking toward x=25. Ground-only shots. The goal opening is y in (-3.66,3.66) on x=25. Ball-center crossing is a simplification; no post rebounds or full-body contact model. Goal width is the official 7.32 m; all other numerical defaults here are engineering starting values, not measured athlete parameters. Freeze them after sanity/pilot checks, or document and approve a single revised configuration before official training.

| Parameter | Initial default |
| --- | --- |
| dt | 0.05 s |
| attacker reset x | 25 - U(14,20) m |
| attacker reset y | U(-5,5) m |
| keeper reset | (23.5,0), zero velocity |
| keeper movement region | x in [13,24.5], y in [-12,12] |
| attacker dribble speed | U(3,6) m/s per episode |
| keeper max speed / acceleration | 4.5 m/s / 8 m/s² |
| effective keeper-ball contact radius | 0.7 m (combined reach, not a body radius) |
| shot speed | U(15,25) m/s per episode |
| direct attacker release distance | U(8,12) m from goal |
| direct attacker shot target y | U(-3.4,3.4) m, x=25 |
| dribble deadline | 5 s |
| total safety horizon | 8 s (160 steps) |

Do not add empirical claims about these defaults. Direct attacker runs straight toward increasing x, maintaining initial y, and must shoot on the first step when release distance or dribble deadline is reached. Its initial y is inside field bounds; direct dribbling cannot run beyond goal before shooting. Every shot targets the goal plane, so its velocity has positive x. During dribbling, ball position and velocity follow attacker. A single shot releases the ball permanently; freeze attacker position/velocity after release (velocity zero), no rebounds or follow-up shots. A later dribbling policy can steer with a bounded heading and positive forward component, respecting field limits and the same release/deadline rules. Do not choose attacker target using future keeper actions.

### 4.2 Shared action and observation contract

Goalkeeper only is learned. Gymnasium Box(-1,1,shape=(2,),dtype=float32) action is desired velocity direction/magnitude, not position. Reject malformed/nonfinite actions, clip finite components, then Euclidean-normalize to norm <=1 to prevent a diagonal speed advantage. Keeper velocity target = max_speed * a/max(1, norm(a)). Limit velocity change to norm <= max_acceleration*dt. Semi-implicit step: update velocity then position; project into movement bounds and zero outward velocity at a blocked boundary. Within each step define motion as a straight line from start to projected endpoint for collision computation; this is the declared discrete-time model, not exact continuous biomechanics.

Observation order (14 float32 fields, normalized by documented fixed physical scales): attacker x,y,vx,vy; keeper x,y,vx,vy; ball x,y,vx,vy; phase (0 dribble, 1 shot); elapsed time. Declare valid Box bounds; handle final observations and check finite values. Ball speed scale must cover maximum shot speed. No hidden future target or scenario seed in observation. Full simulator state includes RNG and opponent latent parameters; keeper observations are partially observable if these parameters are hidden. Do not claim a fully observed MDP or add recurrence by default. Do not add a dive action or observation dimension in M1/M2.

### 4.3 Transitions, event timing and rewards

At step start, both decisions use the same pre-step state. If already in contact, end with interception/save before new motion. For a valid nonterminal state: choose attacker action/release at step start; keeper chooses bounded velocity; when shooting set ball velocity = shot_speed * (target-ball)/norm(target-ball); otherwise ball follows attacker. Compute projected endpoints and relative ball-to-keeper segment. For each possible contact solve the earliest u in [0,1] such that norm(r0 + u*delta_r) <= reach. Handle zero relative velocity and starting overlap; use a documented tolerance for floating point tangencies. Compare earliest contact with ball crossing the goal plane and pitch boundaries. Terminal event with earliest time wins; exact simultaneous goal/contact tie is conservatively a goal, document and test. At goal-plane crossing use interpolated y, strict inside goal => goal; outside or post equality => miss. Sideline or other field exit => miss. Record positions at terminal event, not after it. No infinite episodes; normal shots resolve within the horizon. Unresolved horizon is a technical truncation with zero reward, counted separately, investigated rather than treated as a win. Do not silently carry old goal-first ordering into new physics.

Base reward 0 ongoing, -1 goal, +1 pre-shot interception, saved shot or attacker miss. Use separate outcome labels: goal, save, interception, miss, truncated, ongoing. No shaping initially. Owner-approved development-only reward experiments may compare a common alternate training reward with the sparse control, always using unshaped outcome evaluation. No alternate reward becomes official without a shared, explicitly approved configuration freeze. Preserve all negative results.

Gymnasium reset(seed,options) -> obs,info; step(action) -> obs,reward,terminated,truncated,info. Include scenario_id, opponent_id, steps, outcome, base_reward, shot phase and relevant terminal diagnostics; no test scenario IDs used as input. Use per-episode seeded opponent RNG and separate training/evaluation env instances. Reset all state. Rendering consumes actual state/geometry only; no effect on trajectories or RNG. Headless by default.

### 4.4 Baselines and acceptance

M1: stationary keeper, fresh uniform random keeper, greedy tracking keeper (move toward ball, respecting action cap); no-keeper/disabled-contact sanity fixture to confirm direct shots score when unobstructed. M2: aggressive rush keeper and angle-aware keeper (pre-shot angle bisector at bounded depth; after shot target a reachable interception point using present ball velocity). Use exact same movement limits and observation information as learned agents. Do not weaken heuristics to make learning look good.

Test reference fixtures, deterministic replay and independent streams, bounds/dtypes, speed/acceleration caps, diagonal speed, wall reset, ball attachment, single release, shot flight, hit/tangent/miss/zero relative velocity, swept collision between endpoints, event ordering both ways and tie, goal/post/boundary cases, mirrored trajectories, terminal states and flags, finite horizon, rendering parity, empty goal, baseline rollouts, check_env in Gymnasium/SB3. Report actual counts and runtime. Inspect enough trajectories to catch unrealistic exploits (e.g. rushing always wins or all shots are impossible). If a baseline saturates, document and inspect on development scenarios; no held-out tuning. A passed checker alone is not physics validation.

## 5. Main experiments (M2/M3)

After M1 review, use one shared enhanced environment. Add direct + bounded lateral-dribbling attackers as the training mixture; use independent, seeded scenario draws and fixed mixture weights (initially equal). Define adaptive attacker in advance: it may choose a less-covered target on the goal plane based on current keeper geometry, with bounded shot speed/aim and no future knowledge. Keep this family out of training, reward selection and checkpoint selection. Specify exact dribbling and adaptive formulas at M2; do not implement extra families now. Use fresh validation scenarios from training distribution, separate final in-distribution scenarios, and separate held-out seeds. Freeze IDs/configs before official runs.

E1: PPO and SAC (SB3, CPU, small MLPs), same observation, reward, common gamma initially .99, same total actual transitions, report rollout/update hyperparameters and entropy differences. Compare against heuristics. Begin with timed short pilots, including eval. Target 200k transitions/run if affordable; reduce equally to a common rollout-compatible budget. Target seeds 0/1/2, intermediate evaluation 100 episodes/checkpoint at common step counts, final 500 per seed/opponent if affordable; report actual counts and deviations. Fixed final checkpoint, no picking best held-out scores. Report learning curves vs actual interactions, wall time, final goal prevention and outcomes, mean/std across independent training seeds, not pseudo-replicated episode uncertainty. Record failures; no broad sweep.

E2: frozen policies, common scenario banks per opponent; report goal prevention = (saves+interceptions+misses)/(goals+saves+interceptions+misses), separate actual saves, interceptions, misses, technical truncations. Conditional shot save rate = saves/(saves+goals+misses) among resolved shots; state denominator and optionally on-target save rate if precisely defined. Do not call all non-goals saves. For completed episodes mean base return = 2*goal prevention - 1. Generalization gap = 100*(in-distribution goal prevention - held-out goal prevention), percentage points. Do not compare original and enhanced numerical rates as identical tasks.

E3 conditional: generate 300 pilot episodes and scale toward 1500 only if useful, from documented mixture of random, heuristic and optionally trained keepers on training opponent distribution. Freeze dataset, hash manifest and episode IDs, provenance, train/validation episode split, normalization fit on training data only. Record obs, action, reward, next_obs, terminated, truncated and episode ID. BC bounded continuous actor likelihood or documented regression. IQL uses twin Q targets, expectile V regression, Bellman target using next V with true terminal mask, clipped exponential advantage-weighted actor. Use course examples and original paper; never run online SAC on a fixed buffer and call it IQL. Both train on same frozen data, no environment steps during optimization; evaluate frozen policies afterward. Record behavior policy results and training budget. Cut at Dec 4 if not reliable.

## 6. Repository and notebooks

Use one installable Python package under src/football_rl/ for reusable core/reference dynamics, opponents, baselines, evaluation and (when needed) offline learning. Do not copy simulator code into notebooks or make separate env variants per teammate. Keep automated tests under tests/; configs/ contains only actual experiment config files; notebooks/ is the sequential research narrative; results/ contains compact verified CSV/JSON and figures; local artifacts/ and data/ are ignored. Use one dependency declaration with tested exact versions; project-local Python 3.11 environment preferred, CPU. NumPy, Gymnasium, PyTorch, SB3, matplotlib, pytest and notebook tooling only as needed. Never install into global Python or require W&B. Avoid unnecessary wrappers/scripts; add modules only when reused.

Notebook plan (create only when a milestone needs it; no placeholders):
- 00_reference.ipynb — original mathematical dynamics, audit fixtures, reference trajectories.
- 01_football_end_to_end.ipynb — core rules, reset/step walkthrough, plots, baseline evaluation, PPO smoke, checkpoint reload; first complete deliverable.
- 02_online_learning.ipynb — PPO/SAC assumptions, pilot and reproducible training/evaluation workflow.
- 03_evaluation.ipynb — common scenario evaluation, learning curves and results.
- 04_offline_learning.ipynb — optional frozen dataset, BC/IQL, results.
- 05_data_calibration.ipynb — optional bounded exploratory analysis, explicit provenance; if used for calibration, complete before full experiment freeze.

Markdown cells should explain why each block exists, inputs, shapes, equations, parameters, expected behavior and interpretation of verified outputs. Run from top to bottom with a fresh kernel; include short default smoke mode and explicit opt-in for longer training. Notebooks call source modules; no hidden cell execution order or manual state. Keep small outputs and useful plots; avoid raw logs, giant binary outputs, credentials or absolute personal paths. No duplicate notebooks by teammate, random scratch scripts, redundant README files, or unapproved top-level directories. Scratch work stays in ignored local artifacts. Detail matters now for teammates and agents; streamline after results freeze, not before.

## 7. Team, deadlines and reporting

Suggested workstream roles (not confirmed assignments): A shared simulator/tests/baselines; B online RL; C offline; D evaluation, optional data analysis and presentation. Assign owners before overlapping edits; agents can plan independently but do not implement incompatible interfaces. GitHub is the single source of truth; branches/PRs for changes and explicit handoffs. Keep course materials private and do not copy unlicensed third-party code. Store raw external data locally after checking terms. Cite sources, preserve provenance, distinguish historical vs our results.

Dec 1: M0/M1 core (integrated); Dec 2–3: M2 pilots, bounded diagnostics and calibration; target Dec 3: integration/handover and final configuration freeze; launch official training/evaluation once approved, no later than practical for Dec 4 offline feasibility gate. Dec 5: freeze outputs and prepare slides; Dec 6: rehearse; Dec 7: present. Dates are targets, not guaranteed runtime; protect M3 generalization over further tuning. All members participate. Use real results only. Each handoff lists files, commands, tests and observed outcomes, configuration, artifacts, deviations, blockers and next gate. No claim of empirical validation without execution.
