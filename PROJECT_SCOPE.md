# The Art of the Finish
## Online and Offline Deep Reinforcement Learning in 1v1 Football

**Course:** FINM 33165 — Deep Reinforcement Learning, University of Chicago Financial Mathematics  
**Instructor:** Professor Niels Nygaard  
**Presentation:** December 7, 2026, 3:00 PM (10 minutes + 5 minutes Q&A)  
**Version:** 2.0 — November 30, 2026  
**Status:** Proposed group scope and shared implementation specification

> **Read this first:** This is one common project document for the entire group. Part I explains the research and deliverables in plain language; Part II defines the implementation and experiment contract for teammates and coding agents (Codex, Claude, etc.). Do not independently reinterpret the environment, expand the scope, or change experimental settings without coordinating with the group. This supersedes the earlier penalty-shot project scope.

---

# Part I — Project scope and guidelines for the group

## 1. Project overview

Imagine a striker advancing toward goal in a one-on-one encounter with a goalkeeper. The striker can change direction while carrying the ball; the goalkeeper must anticipate and intercept the attacker. Both have limited movement capabilities and opposing objectives.

We will use a **stylized 1v1 football finishing environment** to study how deep reinforcement learning (DRL) policies learn competitive continuous-control strategies. Our project is a replication and modest extension of the IIT Kanpur CS698R *Penalty Shot Keeper* project, adapted to a more natural football interpretation. We will retain the underlying dynamics as closely as possible and independently generate our results.

The reference project's puck represents the attacker carrying the football, while its movable bar represents the goalkeeper's interception region. This is a mathematical abstraction, not a realistic football physics engine. The attacker advances at a fixed forward speed and can steer laterally; the goalkeeper is restricted to lateral movement. There is no separate shooting action: a finish is successful when the attacker crosses the goal line without being intercepted. A single episode is one attacking encounter, not a penalty shootout or full match.

**No external dataset is needed.** All experience and demonstration data come from our simulator.

## 2. Research question and academic motivation

**Central question:** How do online and offline deep reinforcement learning methods compare in learning effective goalkeeping policies, and how well do those policies generalize to unfamiliar attacking strategies?

We will investigate three specific questions:

| Question | Experiment | Why it matters |
|---|---|---|
| How efficiently can a policy learn to stop an attacker? | PPO vs. SAC vs. heuristic baselines | On-policy and off-policy methods use experience differently. |
| Does a trained goalkeeper learn transferable strategies or just exploit its training attacker? | Evaluate frozen policies against known and held-out attacker policies | Performance on the training opponent alone is not evidence of generalization. |
| Can a policy improve on imperfect demonstrations without collecting new experience? | Behavioral cloning (BC) vs. implicit Q-learning (IQL) | Tests imitation versus reward-aware offline policy improvement. |

### Why this is more than a game-playing demo

In Lecture 12 (November 9), Nygaard said that simply trying to play Pong was probably not interesting enough and that an investigation of an interesting algorithm could be a valid project. He described the grading criteria as how interesting the project is and how well it is executed. In Lecture 14 (November 16), he asked for a presentation with graphs and clear explanations, rather than a mandatory written report. In Lecture 15 (November 18), he confirmed that the topic need not be finance-related.

Our contribution is **not** renaming a simple game or showing a trained agent can win. We use a controlled environment to investigate sample efficiency, transfer across opponents, and learning from fixed imperfect data. A strong heuristic benchmark is important: it is acceptable, and potentially informative, if DRL does not beat it. Similarly, IQL does not have to outperform BC for this project to succeed.

## 3. Reference project and course connection

### Source materials

- [Reference repository: IIT Kanpur CS698R Penalty Shot Keeper](https://github.com/Exploration-Lab/CS698R-Project-Penalty-Shot-Keeper-6)
- [Original report](https://drive.google.com/file/d/1_xkMm-6JUh_VIgNew1a4vPjCpU2wdI5D/view?usp=sharing)
- [Original presentation](https://docs.google.com/presentation/d/1IQWI3DyXmwVcbSVk2tw5AGpj2htmcwmImcwmi7AX3QY/edit?usp=sharing)
- [Environment source](https://github.com/Exploration-Lab/CS698R-Project-Penalty-Shot-Keeper-6/blob/main/gym-env/gym_env/envs/penalty_shot.py)
- [Training source](https://github.com/Exploration-Lab/CS698R-Project-Penalty-Shot-Keeper-6/blob/main/utils/train.py)

The repository includes the environment, heuristic agents, PPO/SAC implementations, other algorithms, training configurations, checkpoints and rendered demonstrations. Review the report and presentation before deciding which results to replicate and which comparisons are extensions. Their full contents and code execution have not yet been verified. No explicit license was apparent in the inspected tree: check reuse permissions, and if unclear, implement the documented method independently rather than redistributing the source. Credit the original authors throughout.

### Course alignment

| Method | Course material | Role in our project |
|---|---|---|
| PPO | Lecture 10 (Oct 28); introduced at end of Lecture 9 | On-policy continuous-control benchmark |
| SAC | Lecture 11 (Nov 4); HW3 Part 2 (Pendulum) | Off-policy continuous-control benchmark |
| Behavioral cloning | Lectures 12–14 (Nov 9–16); HW3 Part 3 | Offline imitation baseline |
| IQL | Offline RL material, especially Lecture 15 (Nov 18) | Reward-aware offline learning |

Use the supplied lecture notes, captions, and course notebooks as references for the mathematics. Ordinary SAC is off-policy but is **not** automatically offline RL: in our online experiments it continues collecting experience. BC and IQL train on a fixed dataset with no simulator interactions during optimization.

## 4. What is in scope?

| Work | Priority |
|---|---|
| Original simulator dynamics, football terminology and a simple football-themed render | Required |
| Random and strong handcrafted goalkeeper baselines; fixed heuristic attackers | Required |
| PPO and SAC goalkeeper training against a common attacker | Required |
| Cross-opponent evaluation and learning curves | Required |
| Frozen demonstration dataset, BC and IQL | Planned; separable, removable if time is insufficient |
| A short gameplay visualization and presentation-ready figures | Required |
| DQN, TD3, DDPG, learned attacker, simultaneous self-play | Not part of the minimum scope; only consider after everything above is complete |

**Explicitly out of scope:** real-world football data, realistic ball-flight physics, separate shooting mechanics, full matches, FPL, 3D graphics, live applications, asynchronous multiplayer server, large hyperparameter sweeps, and additional algorithms for their own sake. Do not build these.

## 5. Experiment plan at a glance

### E1 — Online RL replication (required)

Train PPO and SAC goalkeepers against the same fixed attacker (default: reference sine strategy). Compare their unshaped save rates with random and handcrafted interception policies. Plot performance against environment interactions and report training cost. Use equivalent environment budgets and test conditions.

### E2 — Opponent generalization (required)

Freeze the policies from E1. Evaluate them against the training attacker and at least one different attacker (default: reference smurve, if available and suitable). Include a random attacker if trivial to implement. Measure the change in save rate, including failures. Do not fine-tune on held-out attackers. The comparison is a replication or extension depending on what the original report already covers; do not claim novelty until verified.

### E3 — Offline RL from imperfect demonstrations (planned)

Generate a fixed dataset of goalkeeper trajectories against the same training attacker, using a mix of weaker and stronger keeper policies. Train BC and IQL on the same dataset; compare against the constituent behavior policies and PPO/SAC. Evaluate all using the same environment and held-out opponents. The key research question is whether reward-aware offline learning improves upon imitation, and what limitations arise when the demonstrations cover only part of the state/action space.

The dataset is synthetic and the environment is available for evaluation, but the offline algorithms are forbidden from interacting with it during training. This is a controlled offline RL experiment, not a claim about learning from real footballers.

## 6. Deliverables and presentation

The professor's required deliverable is a presentation with slides, emailed afterward; every teammate presents. A separate written report is not required based on the available lecture instructions. We will nevertheless retain our code, configs and logs for reproducibility and Q&A.

| Output | Minimum content |
|---|---|
| Environment and method diagram | State, actions, dynamics, terminal rewards; simplifications |
| Learning curve | PPO and SAC vs. environment steps, evaluated on common scenarios; heuristic benchmark |
| Results table | Save rate, variability, budget, training time; baseline and learned policies |
| Cross-opponent heatmap | Rows = goalkeeper policies; columns = attacker policies; save rates |
| Offline comparison (if E3 complete) | Dataset composition, BC vs. IQL vs. behavior policies; identical test conditions |
| Gameplay example | Short locally generated clip or trajectory plot; not a substitute for quantitative evidence |
| Conclusions | What we learned, where methods failed, limitations, source attribution |

Suggested 10-minute structure: 1 minute motivation and reference, 2 minutes environment and formalization, 2 minutes methods and experiments, 3 minutes results, 2 minutes offline findings (if available), limitations and conclusion. Adjust division to ensure all members speak. Use actual results only, never example or invented values.

## 7. Workstreams and timeline

Assign owners within the group before parallel coding. A person may own more than one workstream. Do not invent separate environments per teammate.

| Workstream | Responsibility | Depends on |
|---|---|---|
| A — Environment & baselines | Source audit, shared simulator, fixed attacker policies, keeper heuristics, tests and agreed interface | None |
| B — Online RL | PPO/SAC, consistent training budgets, checkpoints and logs | A's frozen interface |
| C — Offline RL | Frozen trajectories, BC/IQL, offline validation | A's frozen interface; stronger keeper checkpoints from B if available |
| D — Evaluation & presentation | Shared evaluator, scenario manifests, figures, interpretation and slides | A; consumes B/C outputs |

| Date | Milestone |
|---|---|
| Nov 30–Dec 1 | Audit reference and course materials; agree interface; pass environment tests; assign owners |
| Dec 2–3 | Baselines, PPO/SAC pilot then matched runs; collect initial results; build offline pipeline |
| Dec 4 | Complete cross-opponent tests; decide whether to retain E3 based on actual progress |
| Dec 5 | Freeze experiment outputs; generate final figures and verify numbers |
| Dec 6 | Finish slides and rehearse within 10 minutes |
| Dec 7 | Present |

**Scope gate:** E1 and E2 are the minimum viable research project. E3 remains in scope now, but if BC/IQL is not working reliably by the December 4 gate, cut E3 (or report only completed BC as imitation, explicitly not IQL). Do not sacrifice baseline comparisons, generalization evaluation or presentation quality to add more models. No requirement to spend every remaining hour on additional implementation.

---

# Part II — Shared technical specification (for teammates and coding agents)

## 8. Instructions that govern every coding session

1. Read this entire document and the current repository README, agreed interface and experiment configs before editing. Use this document as the project scope; ask the group owner to resolve any conflict rather than silently changing specifications.
2. First inspect the reference source, report/slides (if accessible), supplied course material and existing local files. Record what was verified, inaccessible, or inferred. Do not claim reproduction of an experiment whose original settings are unknown.
3. Keep the core simulator and observation/action/reward contracts shared. Work only in your assigned module/branch, and do not overwrite other teammates' work. Do not create a second simulator or evaluator. Avoid simultaneous edits to shared files; coordinate interface changes with Workstream A.
4. Prefer the simplest working implementation. Use a supported RL library or course notebook code where appropriate; there is no requirement to implement PPO/SAC from scratch. Modernize legacy dependencies only as needed. Pin versions, use local logging, and support CPU execution. Do not require W&B, an external API, or special hardware.
5. No broad refactor, extra models, dependency changes, lengthy training jobs or unapproved scope changes. Run a short smoke test first, record its results, estimate runtime from the pilot, and coordinate longer runs with the experiment owner.
6. Never fabricate results, silently omit failed runs, alter the test set after seeing scores, or present reference checkpoints/plots as our own. Record limitations and differences from the reference. Do not modify course starter files or the reference checkout; keep original source read-only.
7. At handoff, list files changed, exact run commands, tests executed and outcomes, artifacts produced, unresolved blockers, and any deviations from this specification. Commit only your work (no large checkpoints or data in Git unless agreed).

## 9. Environment: shared contract

### 9.1 Reference dynamics and terminology

Use the original normalized two-dimensional environment and defaults as the first target. Refer to the authoritative source file in section 3; the table below summarizes the inspected implementation, not a license to improvise the equations.

| Component | Contract |
|---|---|
| Coordinate axes | x = forward progress toward goal, y = lateral movement; normalized coordinates |
| Agents | Attacker carrying the ball and goalkeeper; the ball position proxies the attacker's position |
| Initial position | Original defaults: attacker (-0.75, 0), goalkeeper (0.75, 0) |
| Goal line | Original x = 0.77; crossing anywhere within the modeled lateral domain counts as a goal unless intercepted under the documented terminal rule |
| Action | Each agent outputs one bounded scalar in [-1, 1]; negative/positive values correspond to opposite lateral directions |
| Forward motion | Attacker x increases by a constant step size; lateral increment is that step size multiplied by attacker action, clipped to the lateral bounds |
| Keeper motion | Fixed x; lateral increment depends on action and acceleration state (original consecutive-action indicator and acceleration counter); respect bounds and reset internal state |
| Horizon | Original nominal 90 steps; derive actual terminal timing from the simulator, not an assumption that every episode lasts 90 steps |
| Goalkeeper reward | +1 for save, -1 for goal, 0 intermediate (base reward) |
| Attacker reward | Negative of goalkeeper reward under the base zero-sum game |
| Rendering | Football pitch, attacker/ball, goalkeeper region and goal line; visual goal opening must agree with the actual scoring region; no physics changes for cosmetic realism |

Preserve the original terminal check ordering for the replication unless a verified bug is found and the group approves a correction. The inspected code checks goal crossing before overlap/interception; test simultaneous or near-line cases, document the rule and any correction, and rerun all comparisons under the same version. Do not quietly change collision geometry, velocities or acceleration parameters. Use explicit outcome labels (`save`, `goal`, `truncated`) separate from shaped reward. Unexpected truncations must be investigated and counted separately, not silently interpreted as saves.

### 9.2 Formal model

The joint system is a finite-horizon, two-agent zero-sum Markov game under the base reward. Denote the state by `s_t = (x_A, y_A, x_G, y_G, theta, indicator)` and actions by `a_A, a_G ∈ [-1, 1]`. The goalkeeper maximizes expected terminal reward; the attacker minimizes it. With a fixed, fully observed Markov attacker policy, the goalkeeper faces a single-agent MDP. If a heuristic uses unobserved latent parameters or history beyond the state, disclose partial observability; prefer Markov fixed opponents for the core comparison. If an opponent needs time/phase, derive it from x or explicitly add the same time feature to all policies, recording the change.

### 9.3 Shared API to finalize in Workstream A

Use a Gymnasium-compatible single-agent goalkeeper wrapper for standard PPO/SAC libraries; retain access to the joint dynamics for testing and rendering. This is a proposed common interface, to be frozen after the audit rather than reinvented by each session.

- `reset(seed=..., options=...) -> (obs, info)`; clear acceleration state and episode counters; deterministic given same seed and config.
- `step(keeper_action) -> (obs, reward, terminated, truncated, info)`; internally compute fixed attacker action, advance joint simulator once and return goalkeeper reward.
- Observation: flat `float32` vector with documented field order (proposed: six fields as in section 9.2). Ensure internal indicator encoding, bounds and normalization are consistent; original encoded indicator may be shifted by +3. No future data or hidden information beyond the agreed observables.
- Action: one-dimensional `float32` array with shape `(1,)`, bounded in `[-1, 1]`. Agree on clipping and scalar conversion once. Attacker policy takes the agreed state and controlled RNG; any stateful policy resets each episode.
- `info` includes episode outcome when terminal, step count, and base reward; optionally attacker/keeper positions and shaped reward for diagnostics. All algorithms receive the same state/action semantics.
- Training reward: default to sparse base reward for the cleanest comparison; the reference uses optional exponential shaping. Audit its exact formula and pilot sparse reward. If sparse learning fails or exact replication requires shaping, choose one documented shared shaping configuration for PPO/SAC (and record separately for E3). Do not compare one shaped method with another unshaped method as though only algorithm changed. Evaluation always uses terminal save/goal outcomes, not shaped return.
- Use `attacker`, `keeper`, `ball`, `save`, and `goal` in all new documentation/plots. Legacy `puck`/`bar` identifiers may remain inside a compatibility adapter; do not perform an unnecessary wholesale rename.

### 9.4 Required tests before training

Verify seeded reset, valid observation shape/ranges, action bounds, monotonic attacker forward motion, lateral clipping, keeper acceleration/reset, legal termination, terminal reward signs, goal versus collision ordering, finite episode length, and deterministic replay for identical actions. Demonstrate at least one reproducible save and goal and test the wrapper with each baseline. Document any discrepancy from the reference; run a standard environment checker if using Gymnasium. A renderer failure should not prevent headless training.

## 10. Experiment contract

### 10.1 Baselines and opponent definitions

- Training attacker: original sine heuristic (or documented equivalent); fix configuration before training. If it cannot be recovered, choose a simple bounded Markov lateral policy and record the substitution in the manifest.
- Held-out attacker: reference smurve heuristic or a separately defined distinct attacker. Choose before training and never use its outcomes for tuning or checkpoint selection. Random attacker is an optional extra evaluation column.
- Keeper baselines: uniform random actions and a strong deterministic tracking/interception heuristic (use reference greedy policy or independently implement its documented behavior). A stationary keeper may be included if nearly free. Do not handicap the heuristic just to make RL look better.
- Keep one shared definition of each policy, including parameters and reset behavior. Preserve the distinction between a heuristic's random parameter draws and unseen opponent families.

### 10.2 Training and evaluation budgets

| Setting | Proposed default / rule |
|---|---|
| Online seeds | 3 independent seeds (e.g., 0, 1, 2); pilot one seed first |
| Online interaction budget | Start with 200,000 environment transitions per seed per method (reference trainer default); reduce equally if runtime or convergence pilot requires |
| Evaluation budget | Target 500 episodes per seed/opponent when scenarios are stochastic; use fewer if needed and report actual counts |
| Learning curves | Same predeclared checkpoints by environment steps, e.g., every 10,000 steps (or a common fraction of reduced budget) |
| Model selection | Fixed final checkpoint or predeclared validation-only rule; never select using held-out test opponent results |
| Offline budget | Same frozen dataset for BC/IQL; log optimization steps, batch size, epochs and runtime; pilot small before scaling |
| Test scenarios | Separate from training; common scenario IDs/seeds across policies, including opponent randomness where applicable |

These are group defaults, not professor-mandated counts. Freeze actual budgets after the pilot in one shared config; record changes with reasons. Count true simulator transitions across vectorized environments, not episodes or gradient updates. PPO may collect rollouts in chunks, so report actual budget and match it as closely as practical. Do not pretend repeated identical deterministic episodes are independent data: if fixed starts and deterministic policies yield identical trajectories, report that fact. If variation is needed, add a **separate, shared** seeded initial-position or opponent-parameter robustness scenario set, predeclared and clearly labeled as a variation of the original environment; no changes to core physics. Avoid additional scenario complexity unless it is useful.

### 10.3 Online RL: E1 and E2

Use the same simulator, observations, bounds, training opponent, reward mode, and environment budget for PPO and SAC. Use sensible library or course defaults; log actual network architecture, learning rates, discount, replay/rollout settings and other hyperparameters. Do not conduct extensive tuning. PPO uses clipped on-policy updates; SAC uses an entropy-regularized actor-critic with replay and twin critics. Verify both action scaling and terminal handling.

Evaluate frozen models in the shared evaluator. Predeclare deterministic vs. stochastic action selection; default to deterministic policy means for continuous-action learned policies when supported, with stochastic results separately if needed. Run the same evaluation mode for every applicable algorithm. Do not collect evaluation transitions into training buffers or update normalization statistics from evaluation data.

Compute save rate = saves / completed (save + goal) encounters; report total encounters and truncations separately. With zero-sum terminal rewards, average base return is `2 × save_rate − 1` for completed episodes. Define generalization gap in percentage points as `100 × (save_rate_train_opponent − save_rate_held_out)`. A negative gap is possible. Plot seed-level means and variability (e.g., standard deviation across training seeds), not misleading confidence intervals treating correlated steps or deterministic repeats as independent. Avoid claiming statistical significance with only three seeds. Report sample-efficiency curves and final performance, not merely the best checkpoint.

### 10.4 Offline RL: E3

- Collect complete keeper episodes against the SAME training attacker, using a documented mixture of random, heuristic and trained keeper behavior. If trained checkpoints are unavailable, use the random and heuristic policies; describe quality using measured save rates rather than calling a policy an expert without evidence. Default pilot: 300 episodes total, balanced across available policy sources; scale toward 1,500 total only if useful and computationally feasible. Record counts by source, transitions, outcomes, and random seeds. Keep attacker fixed so changes in goalkeeper behavior quality are interpretable.
- Each row stores `obs`, `action`, `reward`, `next_obs`, `terminated`, `truncated`, `episode_id`, `step`, `behavior_policy_id`, and optional scenario metadata. Store base reward explicitly; use one agreed reward for IQL and label it. Keep provenance and environment/config version. Freeze the training dataset before optimization; save a manifest and checksum. No fresh interactions, live replay-buffer collection, or held-out feedback during BC/IQL training. If a validation split is needed, split by whole episode rather than individual transitions; fit normalization on training data only.
- BC learns the conditional keeper action distribution by negative log likelihood (or documented bounded regression baseline if deliberately simplified). Use a bounded continuous actor. If IQL uses a probabilistic actor, prefer the same actor family for BC so the comparison is interpretable.
- IQL: fit a value network using expectile regression on target Q(s,a) for observed actions; fit Q with reward + discounted next-state value, masking true terminal transitions; fit the actor using exponential advantage-weighted log likelihood of observed actions, with documented weight clipping and target updates. Use the lecture notebook as reference; log expectile, temperature convention, discount, networks, optimization schedule and seed. Handle truncation consistently (bootstrap at time-limit truncation only when the valid next observation is available; never bootstrap a true terminal). Verify finite losses and bounded actions. Do not replace IQL with ordinary SAC on the static buffer and call it IQL.
- Train BC and IQL on identical data, with similar actor capacity and predeclared optimization budgets. Evaluation uses separate simulator rollouts only after training/checkpoint selection; compare the same fixed opponent suite as E1/E2. Report aggregate behavior-policy save rates as baselines, along with BC/IQL and online references. Online methods use different experience access, so do not claim a like-for-like interaction-budget comparison between online and offline methods.
- A second dataset quality mix is OPTIONAL, only if the single mixed-dataset experiment is complete. Do not create a grid of dataset sizes/mixtures or add AWR unless explicitly approved.

## 11. Shared files and reproducibility

Use one repository. The proposed structure below is a lightweight convention, not a mandate to restructure a working codebase. Workstream A should finalize paths in `README.md` before others start editing. Keep machine-specific paths out of committed configs.

```text
README.md                         # installation, ownership, run commands
PROJECT_SCOPE.md                  # this document (or its original filename)
REPLICATION_AUDIT.md              # original settings, risks, verification
requirements.txt / pyproject.toml # pinned environment (choose one)
configs/                          # one frozen experiment/scenario config
src/env/                          # A: dynamics and wrapper
src/baselines/                    # A: attacker/keeper policies
src/online/                       # B: PPO/SAC
src/offline/                      # C: dataset, BC/IQL
src/evaluation/                   # D: shared rollout evaluation and metrics
scripts/                          # thin executable entry points
tests/                            # smoke tests and invariants
artifacts/                        # local checkpoints, dataset, manifests, logs
results/                          # CSV/JSON summary, figures and demo
slides/                           # presentation materials when ready
```

Minimum results contract: one tidy evaluation CSV/JSON with rows per `experiment_id, algorithm, train_seed, checkpoint, opponent_id, scenario_set_id` and fields `n_episodes, n_saves, n_goals, n_truncated, save_rate, mean_base_return, env_steps, train_seconds, config_id`. Use null/not applicable for heuristic or offline fields where appropriate (not fictitious environment interactions). Keep training curve data in machine-readable form; store actual seeds/config versions, dependency versions, and checkpoint paths. Save raw per-episode outcomes when feasible. Figures must be generated from those logged results, not manually typed values.

## 12. First Codex task (do this before expensive training)

The environment owner should give the coding agent this document, the reference link, and course materials if available, and ask it to perform the following bounded task:

> Audit the reference repository and inspect the linked report and presentation if accessible. Review the course PPO, SAC, BC and IQL material. Identify reference dynamics, heuristic policies, reward shaping, actual experiments, and settings. Establish a minimally compatible headless simulator and shared goalkeeper interface; document any dependency or semantics differences. Run the section 9.4 tests and simple baseline rollouts. Write REPLICATION_AUDIT.md and a short README with exact setup/run commands, the frozen interface, test results, and unresolved issues. Do not start full training or build extra features. Return the actual files changed, verified results and blockers. If the original report or repository is inaccessible, state that clearly and do not invent its results.

After A is accepted, B, C and D may work in parallel in separate branches or non-overlapping modules using the shared contract. C can prepare the dataset/BC/IQL pipeline using heuristic trajectories while B trains stronger keepers; freeze the final dataset only once its agreed behavior sources are available. All use D's shared evaluator, not independent incompatible test scripts. Integrate once the smoke tests pass; run a small end-to-end pilot before scaling.

## 13. Definition of done and stopping rule

- The simulator and baselines pass correctness tests; assumptions and differences from the reference are documented.
- PPO and SAC have independently generated, logged results under matched budgets, with shared held-out evaluations and a strong heuristic comparison; any failed method/run is honestly reported.
- E2 includes at least one genuinely held-out attacker policy and a labeled generalization comparison.
- If E3 is retained: frozen dataset, independently trained BC and IQL, no online updates, shared evaluation, and documented dataset composition. If incomplete, state exactly what was completed and cut the rest.
- Results and figures agree with saved logs; the group can explain the state, actions, reward, PPO/SAC differences, and offline assumptions in Q&A.
- The slides fit 10 minutes, credit the reference, present actual results, disclose simplified dynamics and limitations, and every teammate speaks.

**Guiding principle:** reproduce the rigor of the reference project with a small, coherent experiment suite. The 1v1 football environment is the testbed; the research is about learning efficiency, generalization and policy improvement. A negative or inconclusive result is acceptable when the experiment is sound. Do not add more complexity simply because a coding agent can generate more code.
