# Master Coordinator 01 — Historical Retirement Record

**Project:** The Art of the Finish — 1v1 Football Deep Reinforcement Learning  
**Course:** FINM 33165, University of Chicago Financial Mathematics, Autumn 2026  
**Instructor:** Professor Niels Nygaard  
**Presentation:** December 7, 2026, 3 PM; 10 minutes + 5 minutes Q&A; every teammate participates  
**Prepared:** December 4, 2026, for the transition to Master Coordinator 03  
**Historical coverage:** November 30–December 3, 2026, through Coordinator 01's retirement.  
**Repository:** [assortedsphinx6/football-1v1-rl](https://github.com/assortedsphinx6/football-1v1-rl)

> **Status boundary.** This is a historical record, not an instruction to repeat M2, a new research specification, or an alternate TODO. At retirement, M0–M2 were accepted and integrated; M3 and M4 were not yet authorized. That is no longer the current status. The later [December 4 baseline README at `1c82861`](https://github.com/assortedsphinx6/football-1v1-rl/blob/1c82861d5062ea5e2f39d749b05f37de68e16413/README.md) confirms M0–M4 accepted and integrated and the original experiment authorizations consumed. Coordinator 02's closure and current repository governance supersede the old operational gates. The present document adds historical reasoning and provenance for the failure-mode investigation; it grants no permission for new simulations, training, data collection, evaluation, or repository edits.

## 0. Reading guide and evidence conventions

- **Approved:** an owner decision recorded in the source or original handoff. A recommendation is not approval.
- **Executed / reported:** an experiment was run by Codex or a teammate and has saved evidence. This does not necessarily mean the coordinator reran it.
- **Reviewed / reconciled:** Coordinator 01 inspected source or saved evidence and, where recorded, independently recalculated aggregates or checked artifact identity. A Git blob comparison, arithmetic reconciliation, fresh-kernel execution, binary checkpoint reload, and independent replication are different kinds of validation.
- **Proposal / deferred:** discussed but not implemented or not authorized in the historical phase. Not an outstanding current task unless adopted by Coordinator 03 under a new approval.
- **Interpretation / hypothesis:** plausible causal mechanism, not an established result. Distinguish historical interpretation from later M3/M4 evidence.
- **Recovered context:** facts retrieved from available prior-chat excerpts or archived scope/handoff text; not a claim of access to the entire original dialogue.

Primary retirement anchors: [December 3 TODO at `a9b3bf9`](https://github.com/assortedsphinx6/football-1v1-rl/blob/a9b3bf94dad40ea7fea345ebc8e663fa54670b0c/TODO.md), [scope at that checkpoint](https://github.com/assortedsphinx6/football-1v1-rl/blob/a9b3bf94dad40ea7fea345ebc8e663fa54670b0c/PROJECT_SCOPE.md), [AGENTS.md](https://github.com/assortedsphinx6/football-1v1-rl/blob/a9b3bf94dad40ea7fea345ebc8e663fa54670b0c/AGENTS.md), and the original successor prompt, recovered as `Pasted text(5).txt` beginning “Master Coordinator 02 — Official Experiments & Final Delivery.” The pinned TODO is the detailed historical numerical ledger; this document summarizes its key decision evidence and explains implications rather than copying every checklist item.

## 1. Executive handoff: the historical facts most important to the new investigation

1. **The scientific question was never whether we could make a neural goalkeeper win at any cost.** E1 (PPO/SAC and strong baselines) and E2 (independent opponent generalization) were essential. E3 (BC/IQL) was deliberately separable. A negative result against greedy or rush was always acceptable. Preserve frozen outcomes; do not manufacture an RL advantage by weakening the baseline or changing physics.
2. **There were two different football environments.** The minimal IITK reproduction preserves a laterally moving bar and continuously steered forward puck. Scope v2 initially merely reinterpreted the puck as a dribbling attacker. Scope v3 explicitly introduced an independent ground shot and 2D keeper motion as a separate task. Claims about the IITK reward or learning performance cannot be transferred unchanged into v3.
3. **PPO failure changed character over development.** A0 produced nearly constant clipped commands (retreat for one seed, forward-left for another). A2 fixed the practical bounded-likelihood/latent-action issue but did not reliably fix discovery or retention. B3 largely stabilized behavior and improved outcomes; it did not discover pre-shot interceptions in either historical seed. B1 had a more aggressive successful seed, but worse worst-seed/curve-area performance.
4. **Sparse rewards were deliberately retained after tests, not by neglect.** A mathematically valid potential shaping experiment gave mixed algorithm effects. The adapted IITK terminal-distance reward rewarded 548/549 conceded goals positively, encouraging the goal-side wall. Reject that adaptation, not reward shaping in general.
5. **Capacity and GAE were investigated before M3.** Small supervised actors with expert labels reached 75–78% on the development bank. This weakens an actor representational-impossibility explanation. Archived frozen-policy GAE diagnostics found weak pre-release value prediction but no consistent improvement in gradient agreement at larger lambda; no lambda training intervention was performed. Diagnostic ZIP is not in GitHub and must be retrieved separately if its arrays are needed.
6. **SAC discovery has a historical precedent.** Two extended sparse development runs (seeds 17 and 23) discovered their first training interceptions at 34,835 and 33,658 transitions, respectively, despite weak short-pilot results. These are different runs from official M3. Treat apparent cross-run timing regularity as hypothesis-generating, not a universal threshold.
7. **Calibration was evidence-informed, not full validation.** All physical parameters were retained. Reset distribution, acceleration and effective reach are modeling choices. Reach sensitivity is material; shot-conditioned data omit pre-shot interceptions and cannot identify a whole-encounter policy. The adaptive attacker adapts aim only, not timing or evasion; this favors contact before release.
8. **The comparison was designed around actual interactions, not equal compute.** Different optimization schedules, architectures, entropy objectives and episode lengths are substantive qualifications. Historical development and official results are different evidentiary populations.
9. **Development bank reuse and two exploratory seeds matter.** Configuration selection and repeated diagnostics used the same 100 development scenarios; do not treat their scores as unbiased final generalization. Keep all original negative evidence, and maintain the distinction between seed-level and scenario-level uncertainty.

## 2. Original course requirements and academic motivation

### 2.1 Direct professor guidance, not a project-specific endorsement

Course sources supplied to the ChatGPT Project include `FINM33165_Captions_01_Foundations_and_DQN.md`, `FINM33165_Captions_02_Policy_Gradients_PPO_SAC.md`, `FINM33165_Captions_03_Offline_RL_and_Project_Guidance.md`, the course ZIP, homework, completed SAC and imitation notebooks, and the original IITK report/slides. Course material is private; cite it in class and use it for understanding, not as material to publish in the Git repository.

Lecture 12 (November 9): the actual caption transcript discusses teams of 3–5, notifying the professor of membership and ideas, obtaining feedback, and using AI to generate ideas or code. The professor cautioned that simply playing Pong was probably not interesting enough. He emphasized how interesting the project is and how well it is executed, without a grading formula. A substantive algorithm investigation or useful real-life problem was welcome. This motivated a research question about learning efficiency and generalization rather than just a football animation.

Lecture 14 (November 16): presentation with explanatory graphs and slides, submitted by email; no separate mandatory written report was identified in the available instructions. Lecture 15 (November 18): the topic does not have to be finance-related. The final 10-minute presentation and 5-minute question period, Dec 7 at 3 PM, are recorded in the group scope; every teammate presents. Team size, AI permission and presentation guidance are actual course guidance. The particular simulator, algorithm choices, seed counts, budgets and milestone gates are our project decisions, **not requirements imposed by Professor Nygaard**. There is no recovered professor approval of this exact project design.

### 2.2 Course alignment

| Course material | Role in historical design |
|---|---|
| Lecture 9/10 (Oct 26/28), PPO and policy-gradient methods | Clipped surrogate, importance weighting, GAE, stochastic continuous actor; course Walker2D PPO notebook inspired the transformed action experiment. |
| Lecture 11 (Nov 4), SAC; HW3 Part 2 Pendulum | Off-policy replay, twin critics, entropy-regularized policy improvement, multiple seeds and data efficiency. |
| Lectures 12–14, imitation/BC; HW3 Part 3 CartPole | Supervised imitation baseline; discrete course actor would require a continuous bounded adaptation. |
| Lecture 15, IQL and course teaching notebook | Expectile value regression, implicit value maximization from fixed data, advantage-weighted policy extraction. |
| HW2 and other policy-gradient material | Explain estimator bias/variance and optimization behavior, not merely report curves. |

The earlier plan used libraries instead of implementing standard PPO/SAC from scratch. This was consistent with the course guidance permitting AI-assisted implementation, and concentrated work on controlled experiment design and interpretation. The group retained mathematical explanations, reproducible notebooks, actual logs, and code for Q&A. Ordinary online SAC is off-policy but not automatically offline RL.

## 3. Initial direction, topic selection and scope evolution

### 3.1 November 30: original penalty-shot proposal (pre-v2, sometimes called v1)

Recovered file: `FINM33165_Penalty_Shot_Project_Scope.md` (proposed November 30). Its question was how on-policy, off-policy and offline DRL methods learn interception policies and transfer across opponent strategies. The original source was already a compact continuous-action game with heuristic agents and saved artifacts. It was much easier to audit and execute on CPU than a large sports engine. E1 proposed training PPO and SAC against the same fixed sine kicker; E2 proposed an unfamiliar Smurve or other heuristic; E3 proposed BC/IQL on a frozen synthetic mixed-quality dataset. No external data were needed. Original shaping was to be preserved if feasible, with unshaped evaluation. DDPG, TD3 and joint self-play were optional only if nearly free; DQN and expansive game mechanics were not core work.

The original plan was to reproduce a defensible subset of the reference, potentially add one focused extension, and deliver a rigorous experiment within the deadline. The user explicitly preferred necessary rather than excessive research breadth. Full reference learning reproduction was not a requirement once its provenance and limitations were investigated.

### 3.2 The terminology change: why “penalty shootout” was misleading

The reference's attacker/puck continues to steer after it begins moving. A real penalty taker cannot continuously steer a ball after kicking it. The reference also has no independent shot or conventional penalty release; it is a pursuit/interception problem. The user asked whether it could be described as 1v1 finishing instead, then considered whether another sport fit better. The recovered original user decision was: **“no i am doing 1v1 finishing”**. The assistant's recovered alternative-sport discussion named ice hockey breakaway, air hockey, handball, rugby and basketball, as well as football 1v1; football was recommended. The exact ranking or detailed comparative arguments of that answer could not be recovered. Do not invent those reasons or treat those sports as implemented alternatives. The defensible original reason for football was the clearer reinterpretation of puck as attacker carrying a ball, bar as keeper interception region, while retaining original equations.

The user requested a rewritten Markdown scope that was readable to teammates as well as explicit enough for Codex/Claude. The title became **The Art of the Finish**. This was a human research contract, not just an agent prompt. The user subsequently requested incremental repo/project setup and moved the chat into the new ChatGPT Project, with the scope made available as a project source.

### 3.3 Version 2.0 — November 30, reference-first 1v1

[Version 2.0 at `e223553`](https://github.com/assortedsphinx6/football-1v1-rl/blob/e223553b61aec05ed1e3979ee202efe73789c903/PROJECT_SCOPE.md) is the first pinned repository scope. The corresponding recovered attachment is `FINM33165_1v1_Football_Project_Scope.md`. V2 still used the original normalized x/y environment: fixed keeper x, lateral control, no separate shooting action, attacker crossing the goal line while carrying the ball. The visual reinterpretation was explicitly not a realistic football simulator. Proposed observation was six scalar fields, pending audit; preserve exact terminal ordering and document flattening differences. The v2 E1/E2 design was sine versus Smurve; reward shaping and modern implementation compatibility remained open questions.

V2 included optional random attacker, alternative dataset quality mix only if core offline work complete, no broad sweeps, no separate FPL/full matches/live application/3D/server. It proposed one shared environment and evaluator, paired scenarios, three seeds, a roughly 200k interaction budget, fixed final checkpoint or predeclared selection, and 500 evaluation episodes per seed/opponent if affordable. Its suggested top-level module tree was a convention, not a mandate to split a small package into many subprojects.

### 3.4 Version 3.0 — December 1, independently implemented enhanced 2D task

[Version 3.0 at `559ddfa`](https://github.com/assortedsphinx6/football-1v1-rl/blob/559ddfade2baf4af96c2ec0d018cf6b9c391a83b/PROJECT_SCOPE.md) changed the scientific implementation, not just naming. After the reference audit found a dominant greedy baseline, difficult legacy reproduction and a lack of separate shooting, owner approved an end-to-end enhanced football direction. The old mathematical environment became M0, a separate sanity/replication anchor; the enhanced task became the main E1/E2/E3 experiment. More physically interpretable ground-shot dynamics introduced meaningful pre-shot positioning, shot interception and keeper longitudinal motion. The environment remained intentionally stylized, not a fully realistic simulator.

The group explicitly chose to establish a working notebook-led prototype first, rather than delay implementation for exhaustive research or invent many extensions. Full old-environment PPO/SAC learning reproduction became optional. No new opponent family or algorithm added without approval. Limited data-informed parameter plausibility checks became acceptable in parallel before freeze; unlike v2, this was no longer an absolute prohibition on external data. Simulator-generated transitions remained the only RL training data. The revised research question: **Can reinforcement learning develop effective goalkeeping strategies in a 1v1 football environment?**

### 3.5 Version 3.1 — clarified governance, not altered physics

[Version 3.1 at retirement](https://github.com/assortedsphinx6/football-1v1-rl/blob/a9b3bf94dad40ea7fea345ebc8e663fa54670b0c/PROJECT_SCOPE.md) preserved v3.0 scientific breadth, mathematical interface and core deliverables. It clarified calibration before freeze, explicitly authorized bounded development-only reward/action/optimization diagnostics subject to owner approval, distinguished M2 integration from official configuration freeze, and captured the completed diagnostic decisions. Final parameter approval, integration approval, exact configuration freeze and official execution were separate gates. `AGENTS.md` and `TODO.md` carried current status; old uploaded Markdown files were historical snapshots.

Important distinction for the new investigation: adopting v3 was an approved **pre-results** scientific redesign. Post-test variants must be new experiments, not retroactive revisions of the accepted task.

## 4. Alternatives, rationale and scope discipline

[Research notes at retirement](https://github.com/assortedsphinx6/football-1v1-rl/blob/a9b3bf94dad40ea7fea345ebc8e663fa54670b0c/docs/RESEARCH_NOTES.md) contain the detailed original literature and design review. The alternatives actually assessed were:

| Alternative | Advantage | Historical decision / reason |
|---|---|---|
| Original IITK simulator alone | Transparent, fast, close replication | Retain as M0/fallback; greedy near ceiling, old dependencies, limited football decision structure. |
| Google Research Football | Full football engine, Academy tasks and realistic interactions | Reference only; native setup and discrete action interface complicate ordinary continuous SAC. |
| VMAS | Lightweight vectorized multi-agent simulation, controllable football | Strongest documented software alternative; additional integration/dependency and GPLv3 source considerations. Reference only. |
| RoboCup Soccer Simulator | Mature player/ball mechanics and keeper actions | Reference only; server/client protocol and integration effort not appropriate to deadline. |
| Custom enhanced NumPy/Gymnasium 2D | Exact control of definitions, CPU friendly, small reproducible experiments | Selected; required strong event/collision tests and documented simplifications. |
| Learned attacker, self-play, competitive co-training | More endogenous game strategy | Deferred; moving opponent distribution and unstable learning would obscure controlled comparison. |
| More DRL algorithms (DQN, DDPG, TD3, AWR, others) | Wider comparison | Not required; continuous PPO/SAC and conditional BC/IQL already address course concepts. DQN is not a direct fit to continuous controls. |
| Full match, defender, vertical shot, rebound, dive, realistic biomechanics | Greater football realism | Deferred; introduces extra state/action complexity and calibration requirements. |
| Separate app, dashboard, high-fidelity render | Appealing demonstration | Not the research contribution. Use actual trajectories and compact figures from notebooks. |

Sports research used to motivate design rather than fit constants: Shafizadeh et al. ([1v1 interceptive actions](https://pubmed.ncbi.nlm.nih.gov/26652039/)) associates successful interceptive action with longitudinal closing; goalkeeper biomechanics work ([Ibrahim et al.](https://pubmed.ncbi.nlm.nih.gov/30036138/), [preparatory posture](https://pubmed.ncbi.nlm.nih.gov/33344939/)) supports considering future dive/commitment mechanics but cannot validate a circular reach model. The original human computer-game literature (McDonald et al. 2019, [Nature Communications](https://doi.org/10.1038/s41467-019-09789-4)) concerns competitive direction changes, not real match trajectories. Associated OSF and behavior code were noted but not necessary or verified as a downloaded dataset. Full sports-alternative discussion was recovered only in excerpts, not in entirety.

## 5. Reference replication — what was and was not reproduced

**Primary source:** [IIT Kanpur CS698R Penalty Shot Keeper pinned `c70199b72f7ac15f4c0ec2b45b736d41036eb08e`](https://github.com/Exploration-Lab/CS698R-Project-Penalty-Shot-Keeper-6/tree/c70199b72f7ac15f4c0ec2b45b736d41036eb08e), November 29, 2021. Authors Akshat Sharma, Devanshu Singla, Naman Gupta, Sarthak Rout; supervised by Prof. Ashutosh Modi. [Report](https://drive.google.com/file/d/1_xkMm-6JUh_VIgNew1a4vPjCpU2wdI5D/view), [slides](https://docs.google.com/presentation/d/1IQWI3DyXmwVcbSVk2tw5AGpj2htmcwmImcwmi7AX3QY/edit). Local copies are `Original IIT Kanpur Project Report.pdf` and `Original IIT Kanpur Presentation.pptx`. See [REPLICATION_AUDIT.md](https://github.com/assortedsphinx6/football-1v1-rl/blob/a9b3bf94dad40ea7fea345ebc8e663fa54670b0c/docs/REPLICATION_AUDIT.md) for exact code links and probes. No explicit license was found in the inspected reference tree; independent implementation and attribution, not wholesale copying source or checkpoints.

### 5.1 Exact reference semantics

- Attacker starts (-0.75, 0), keeper (0.75, 0), goal plane x=0.77. Both scalar actions are clipped to [-1,1]. With `v=1.52/90`, attacker x advances by v and y by v times action, bounded to [-1,1]. Keeper x fixed.
- Keeper lateral motion uses previous acceleration counter `theta`: `(2v/3)(1+0.85 theta) a_keeper`, then clip y. Signed streak counts sustained actions of magnitude at least .8, saturates at ±3; a reversal clears to zero for one step, wall or subthreshold clears. Theta increments when updated streak magnitude is three, else resets. Fourth consecutive maximal command first moves at increased speed; reversal still uses previous speed on that step.
- Native tuple includes four coordinates, theta, and signed streak shifted by three. Reference flattening one-hots two discrete fields (36 and 7 categories), producing 47 inputs rather than six scalars. Six scalar fields retain information but change representation.
- Base reward zero ongoing, +1 save, −1 goal, attacker negative via wrapper. Goal check first: `0.77-(x_A+1/64)<.001`. Contact otherwise requires strict axis-aligned `|x_A-x_G|<3/128` and `|y_A-y_G|<35/192`. Checks at endpoints, not swept segments. `max_episodes` parameter controls speed, not an independent timeout.
- Terminal-distance training wrapper `2 exp(-k d²)-1`, d Manhattan separation; k=3 for keeper, k=25 in puck mode before sign reversal. Intermediate rewards remain zero. Reference report's shaping and gamma descriptions differ from checked source in places. Close conceded goals may receive positive shaped reward.

### 5.2 Verified terminal probes

| Fixture | Observed result |
|---|---|
| Both choose zero throughout | Save at step 88 |
| Attacker +1 throughout, keeper zero | Goal at step 90 |
| Attacker +1 steps 1–12, zero 13–88, −1 89–90; keeper zero | Simultaneous goal/contact at step 90; goal wins |
| Keeper +.8 three steps then −.8 four steps | Shifted indicators 4,5,6,3,2,1,0; counters 0,0,1,0,0,0,1 |

Historical audit ran the original base environment with a temporary Gymnasium substitution for legacy Gym import; old trainer, renderer and trained checkpoints were not run. M0 implemented documented dynamics independently and reproduced fixtures. Do not describe M0 as reproducing a historical learning curve.

### 5.3 Original opponents, baselines, and historical results

- Sine attacker action `A sin(pi f t/90)`, `A~U(.8,1)`, `f~U(-2,2)`; lateral coordinate accumulates the action. Fixed start/phase in code. Hidden episode parameters make the observation partially observed. Policy caches by environment ID.
- Smurve sampled 92-point smooth curves from legacy `surgebinder`/Smurves package; uses global Python and NumPy random sources, hard-coded default speed in differencing. Seeded generator raised ragged-array ValueError in two NumPy environments during audit. Separately pregenerated validated paths or a separately named late-reversal surrogate were considered; neither adopted for the enhanced task. Proposed surrogate `s A tanh((tau-t)/4)` with random sign, `A~U(.8,1)`, `tau~U(55,75)` was not Smurve and not an implemented result.
- Greedy keeper original action `sign(y_A-y_G)`. Reference random keeper repeats a seeded action sequence, unlike our fresh uniform random keeper. The report's heuristic matrix gave greedy +1 against listed attackers. PPO best test mean .96 against sine (implied 98% saves) and 1.0 against Smurve; DDPG/TD3 1.0. Report prose and table conflict for PPO sine. No published verified SAC score: repository has SAC code and checkpoint only. Nine tracked policy log files are empty; accessible run provenance insufficient. Video names suggest transfer examples, not a complete systematic generalization study.
- Tianshou 0.4.4 default 20×10k transitions, 10 training/100 test environments, PPO collect ten episodes/repeat twice, SAC update-per-step .1, replay 10k; actual runs could overshoot. Source/report conflict on PPO gamma (.99 vs appendix 1). Legacy PPO Gaussian bounded mean then Box clip, separate 128×128 networks; SAC config includes 128×128, tau .005, gamma 1, n-step targets, entropy tuning. See audit for exact distinction from modern SB3.
- Historical reliability concerns: same seed base for train/test, shared opponent caches keyed by environment ID, stochastic PPO vs deterministic SAC test defaults, exploration hooks/wrappers, module-level callback `policy=None` vs local policy, possible unbound save callback, no raw independent seed records. Treat as reproduction caveats, not proof every original result is wrong.

### 5.4 Modernization decision

Legacy Gym four-return API, NumPy constraints, Tianshou and renderer/Windows FFmpeg requirements would consume time for little benefit. Use independent small reference module plus enhanced environment, Gymnasium five-return API, pinned SB3/PyTorch/NumPy, Python 3.11, CPU, pytest, CSV/JSON and local artifacts. No W&B or global installs. Preserve mathematical reference checks, distinguish the new training system. The actual pinned environment ultimately included Python 3.11.4, SB3 2.7.1, Gymnasium 1.2.2, Torch 2.9.1, NumPy 2.2.6 (consult historical `pyproject.toml`/run manifests for complete pins).

## 6. Mathematical and implementation design of the enhanced task

The authoritative equations, units and acceptance requirements are in v3/v3.1 scope. This section records the rationale most relevant to failure analysis.

### 6.1 Frozen physical model selected before official training

| Parameter | Value retained |
|---|---|
| Pitch | [0,25] × [-12,12] m; goal x=25, strict y∈(-3.66,3.66), width 7.32 m |
| dt | .05 s (20 decisions/s) |
| Attacker reset | x=25-U(14,20) m, y=U(-5,5) m |
| Keeper reset | (23.5,0) m, stationary |
| Keeper bounds | x∈[13,24.5], y∈[-12,12] |
| Dribble speed | U(3,6) m/s, per episode |
| Keeper speed and acceleration caps | 4.5 m/s, 8 m/s² |
| Contact reach | .7 m combined effective reach |
| Shot speed | U(15,25) m/s, per episode |
| Release distance | U(8,12) m from goal (longitudinal depth) |
| Shot aim | y∈[-3.4,3.4] at goal plane |
| Dribble deadline / safety horizon | 5 s / 8 s (160 frames) |

Only official goal width is a fixed sport rule; most other values are engineering modeling choices informed to varying degrees by plausible scales. See §10 for calibration. Ground-only, no dive, rebound, follow-up, body interaction or realistic aerodynamics. The attacker carries the ball until release; then ball travels at constant velocity toward a sampled target and attacker is frozen. All standard shot aims are on target; zero misses are structurally expected, not evidence of real-world shot accuracy. Empty-goal check is essential. The task is a stylized 1v1 encounter, not a penalty shootout or a validated biomechanics model.

### 6.2 Shared observation, action and reward

Goalkeeper action is `Box(-1,1,shape=(2,),dtype=float32)` specifying desired velocity. Clip finite inputs componentwise; reject malformed/nonfinite; divide by max(1, Euclidean norm) to avoid diagonal speed advantage. Velocity changes by at most `a_max*dt`; semi-implicit velocity then position; project bounds, zero blocked outward component. Within frame use linear motion between projected endpoints for collision. The acceleration cap bounds commanded free movement; wall projection is a modeled instantaneous reaction.

Observation is normalized 14-vector: attacker position/velocity (4), keeper position/velocity (4), ball position/velocity (4), shot flag and elapsed time. Fixed physical scales are documented. Hidden future release distance, aim, shot speed and steering parameters are not features; no scenario ID or opponent future actions. Full simulator state can be Markov, but policy observation generally is not. No recurrence initially. All policies get the same observable information, though geometric heuristics have known model structure. Absolute coordinates and duplicated attached-ball fields may affect learning efficiency; the architecture can express useful relative geometry, but must discover it.

Sparse reward: 0 intermediate, −1 goal, +1 save/interception/miss, 0 technical timeout. Outcomes logged separately. This is a goal-prevention metric, not literally a save rate; a technical truncation is not a win. With resolved episodes, mean unshaped return=2×prevention−1. Conditional shot-save denominator excludes pre-shot interceptions. Gamma .99 favors early positive termination relative to late success; time-discounted and undiscounted objectives need not agree exactly. For fixed scripted attackers, conceded-goal timing within the same scenario is policy-independent conditional on concession, so retreat does not generally postpone a goal for discount benefit.

### 6.3 Event geometry and physics validation

At start both decisions use same pre-step state. If starting contact, terminate before new motion. Otherwise compute bounded keeper endpoint and ball/attacker motion, release if threshold/deadline reached. For relative ball–keeper segment `r(u)=r0+u*delta_r`, solve earliest `||r(u)||≤R` for u∈[0,1]; compare against earliest boundary crossing. Chronological earliest event wins. Exact legal-goal/contact tie is goal; contact/non-goal exit tie is contact. Goal strict interior, post equality miss, ball-center crossing simplification. Record terminal positions at fractional event time. No unnoticed tunneling between frames. This intentionally differs from M0's original endpoint overlap/goal-first rule.

Tests cover reset/seed replay, shapes/dtypes, cap and reversal, walls, reflection, ball attachment, release, swept contact, tangency and zero relative velocity, goal/post/boundary conditions, ordering/ties, finite horizon and timeout, rendering parity, empty-goal, and Gymnasium/SB3 checkers. A passed interface checker alone does not validate physics. Rendering consumes actual state, never changes dynamics or RNG.

### 6.4 Opponents and heuristics

M2 introduced direct and bounded sinusoidal dribbling as equal-probability training mixture. Direct and adaptive move straight before release. Dribbling heading follows `A sin(2 pi f t + phi)` with bounded sampled amplitude/frequency/phase and positive forward component; touchline clipping prevents attached-ball exit. Actual parameter values are in `src/football_rl/opponents.py`. Adaptive aim uses current pre-step keeper position to maximize distance to one of five legal ball-to-goal segments (−3.4,−1.7,0,1.7,3.4), ties resolved with seeded aim sign; no future keeper-action knowledge. It does **not** react to keeper during dribble or alter release timing.

Heuristics: stationary zero; random fresh seeded uniform two-component action; greedy full-speed current-ball pursuit; rush leads ball by up to one second before release; angle tracks angle bisector at bounded depth. Rush/angle after release forecast a finite set of feasible constant commands to intercept visible ball flight under shared actuator, then replan; not proof of optimality. Strong geometric inductive bias is intentional. Preserve greedy and rush even if outperform RL. Explicitly label model knowledge versus hidden future info (none).

Structural implication, known from design rather than proven algorithm cause: early contact prevents the shot, including the adaptive rule; attackers cannot evade a rushing keeper. A future separately approved reactive timing/evasion variant could test whether approaching has strategic downside, but no post-hoc primary-task change is justified. The adaptive test measures robustness to changed aim-selection mechanism, not a fully adversarial game equilibrium.

## 7. M0–M1 execution and review chronology

### 7.1 Repository organization and checkpoints

Owner created private repo, project instructions and shared scope; invited teammates (acceptance not independently verified at setup). Initial audit branch `phase-a1-reference-audit`; M0/M1 accepted and integrated Dec 1 via [PR #1](https://github.com/assortedsphinx6/football-1v1-rl/pull/1), merge `3e30d261a9ac764133319a05e58d63b5bad7c6b4`; reviewed `210347fc6393a9a9e3b2c975d54969dddf7f8a45`. Coordinator checked all 26 tracked blobs versus expected versions. Codex reported 66 passing tests and both notebooks freshly executed. Coordinator reconciled saved evidence but did not independently rerun tests or models during merge.

Notebook-led package: `src/football_rl/`, `tests/`, `configs/`, `notebooks/`, `results/`, local ignored `artifacts/` and data. `00_reference.ipynb` demonstrates original fixtures; `01_football_end_to_end.ipynb` walks through enhanced transition and tests, heuristics, PPO smoke, checkpoint reload and actual replay. No giant checkpoints/data/private course content in Git. Reusable code in modules, notebooks explain equations/shapes/outputs, no duplicate simulators.

### 7.2 M1 evaluated outcomes (historical bank only)

| Keeper | Goals | Shot saves | Pre-shot interceptions | Prevention (128 scenarios) |
|---|---:|---:|---:|---:|
| Stationary | 96 | 32 | 0 | 25.0% |
| Random | 94 | 34 | 0 | 26.6% |
| Greedy | 32 | 75 | 21 | 75.0% |
| PPO smoke | 94 | 34 | 0 | 26.6% |

All 512 policy/scenario evaluation episodes resolved, no misses/truncations; additional 64 empty-goal development encounters all goals. Greedy conditional shot saves 75/107. PPO seed17 4,096 transitions, 97 completed training episodes, recorded 1.442 s training; 45 actions matched after reload. Random and PPO same totals but different paired outcomes (24 each unique, ten both, 70 neither). Smoke validated pipeline, not convergence. Coordinator reconciled 768 total policy-scenario records including other development evidence.

**Important corrected attribution:** 36 saves +12 interceptions in the 64 historical M1 development scenarios were greedy, not PPO. Codex reported M1 PPO replay 10 saves/0 interceptions on those same 64 IDs; separate 128-scenario PPO evaluation had 34 saves. Correction recorded at Sandbox B review. Do not inherit the erroneous PPO figure or conflate banks.

The selected first M1 replay was a conceded goal; kept as preselected example rather than cherry-picked success. M1 replay reproducibility required reading the pitch from historical manifest and isolating outputs after defaults could change. Earlier M1 development/eval IDs (1000–1063, 10000–10127) were treated as inspected development data rather than untouched final banks. No historical results should be overwritten when replaying a notebook. Evidence: `results/m1_smoke.json`, `results/m1_episodes.csv`, `configs/ppo_smoke.json`, `results/m1_ppo_replay.gif`, `results/m1_ppo_encounter.png`, `notebooks/00_reference.ipynb`, `notebooks/01_football_end_to_end.ipynb`.

## 8. M2 online learning and failure investigations — executed evidence

**All numerical rates here are historical development results on a reused 100-encounter bank, unless stated otherwise.** They precede M3 and are not independent final evidence. Detailed manifests, archive rows and profiles are linked in §14. The historical bank is [910000000,910000100) with 50 direct/50 dribbling; named training, final IID and held-out ranges were separated. The training IDs are sampled, not reused scenario input features. Same policy seed and scenario stream paired across methods; episode-length changes mean equal step budgets do not imply equal scenario counts.

### 8.1 Initial readiness and short/extended sparse pilots, December 2

Readiness `60281b8347f10ee74b2778de6ee9de7efcbe850d`; extended behavior diagnostics `6dfec52abb89f34f4f615ae59a498b58431b3a21`. 3,182 readiness and 14,108 diagnostic records independently reconciled by Coordinator 01; Codex reported 87 passing tests and fresh-kernel notebook. Five baseline rates on the common dev bank: greedy 81%, rush 75%, angle 56%, stationary 35%, random 29%. No recorded reserved accesses.

| Actual steps | Seed | PPO | SAC |
|---:|---:|---:|---:|
| 20,480 | 17 | 22% | 1% |
| 20,480 | 23 | 27% | 31% |
| 20,480 | 41 | 40% | 18% |
| 102,400 | 17 | 1% | 70% |

The short pilots initially suggested both methods were poor; no pre-shot interceptions across 2,715 completed short-pilot training encounters. Extended seed17 SAC first intercepted at transition 34,835, 135 total training interceptions and 52 saves+18 interceptions at endpoint, approach speed +3.29 m/s vs −.44 at short endpoint. PPO seed17 retreated to goal-side wall; last-window raw Gaussian clipping 99.6%, advantage SD .024 (short endpoint .344); critic explained variance high despite poor policy. Stochastic evaluation did not rescue failed PPO. SAC recovered at lower temperature. Observed discounted ranking agreed with unshaped prevention in that diagnostic, not proof gamma is irrelevant. No interface/buffer defect identified in source/evidence audit.

This motivated replication at a second long seed, not an algorithm conclusion from one run. Exact historical diagnostic paths: `results/m2_readiness.json`, `results/m2_episodes.csv`, `results/m2_diagnostic_runs.json`, `results/m2_diagnostic_behavior.json` at their relevant commits; `notebooks/02_online_learning.ipynb` was incrementally extended then archived by Coordinator 02 as `notebooks/02_m2_readiness_archive.ipynb`.

### 8.2 Extended sparse replication and potential shaping, December 3

[Commit `eb89a6d`](https://github.com/assortedsphinx6/football-1v1-rl/commit/eb89a6d2393cf9d2344e38fee67dc97fee81bf87); `results/m2_reward_sandbox/`. Owner approved matched 102,400-step seed23 sparse replication and potential-shaping conditions, no other changes. Seed23 stream 27184 (seed17 27183). Coordinator reconciled 19,742 rows, 409,600 transitions, 104 scheduled evaluations; Codex reported 95 tests, checkpoint reloads, notebook and M1 parity. No independent runtime rerun by coordinator.

| Reward | Seed | PPO | SAC |
|---|---:|---:|---:|
| Sparse | 17 | 1% | 70% |
| Sparse | 23 | 4% | 74% |
| Potential shaping | 23 | 21% | 48% |

Potential `Phi(s)=-min(||ball-keeper||/25,1)`; `r'=r+.99 Phi(s')-Phi(s)`. True terminal Phi=0; technical truncation uses actual final observation and nonzero potential with correct bootstrap. Tests checked dynamics/observation parity, reward-buffer semantics, telescoping residual <4.9e-8. Invariance under appropriate terminal treatment preserves discounted policy ordering, not optimization or undiscounted prevention. See Ng, Harada & Russell (1999), [policy invariance under reward transformations](https://wordpress.andrewng.org/index.php/publication/policy-invariance-under-reward-transformations-theory-and-application-to-reward-shaping/).

Seed23 sparse PPO exhibited constant forward-left rather than retreat; 13 training interceptions, zero final. Shaped PPO 23 training interceptions and six final (15 saves). Sparse SAC first training interception 33,658, endpoint 55 saves+19 interceptions; dropped to 1% at 28,672 before recovery. Shaped SAC had no training/final interceptions, median release x23.12 vs sparse 19.28, approach +.35 vs +3.27 m/s. AUC PPO sparse/shaped 16.48/21.10%; SAC 46.04/29.92%. This is mixed evidence, not a theorem that shaping is harmful. Decision: sparse shared reward retained. Asymmetric goal penalty (+1 success, more negative goal) explicitly deferred/untested; gamma=1 resolved binary outcomes yields an affine objective change, whereas discounting/entropy/optimization can alter behavior.

### 8.3 Sandbox A: bounded action parameterization and IITK-style terminal reward

[Reviewed `18b8708`](https://github.com/assortedsphinx6/football-1v1-rl/tree/18b870855580e843baacbf3b0bcae3225a37ed9e/results/m2_action_sandbox); `configs/m2_action_sandbox.json`. Twelve new runs, 1,228,800 transitions, 58,591 ledger rows and 312 scheduled checkpoint summaries; coordinator independently reconciled ledgers/source and archive blobs. Codex reported 106 tests, 16 checkpoint reloads and notebook execution/preservation. No independent Python rerun. Existing sparse controls reused; do not double-count controls as additional independent seeds.

- A0 ordinary Gaussian latent actions, Box clipping. A1 applies tanh to Gaussian mean, then samples/clips. A2 applies tanh to Gaussian **sample**, computes corrected likelihood and retains original latent sample even if float action rounds to boundary. SB3 keeps optimizer/rollout/GAE. Class 10 Walker2D used tanh-transformed samples but latent Gaussian entropy and inverse-tanh reconstruction; A2 explicitly computes transformed entropy via 32-node Gauss–Hermite quadrature. IITK's policy had bounded mean, not fully transformed Gaussian samples. Distinguish latent likelihood, submitted Box action and effective disk-capped physical command.
- A0/A1 clipping need not make a latent-action policy gradient mathematically invalid. Multiple raw actions map to same physical action, causing poor useful exploration and flat effective response; practical rather than necessarily formal invalidity. A2 likelihood ratio uses same preimage so Jacobian cancels in ratio, but matters for density/entropy. Action saturation may persist even without clipping. After Box tanh/clip all methods still share disk projection and acceleration limits, so entropy in command space need not imply physical exploration.
- A0 sparse pre-release clipping 99.6%/99.97%, A1 53.6%/64.1%, A2 zero actual clipping but near-boundary saturation 1.4%/93.9%. A2 seed23 first training interception at 19,913, 53 training interceptions and four endpoint interceptions despite 14% overall prevention. Thus PPO **can** discover interception under some configurations; discovery/retention not identical.

| Policy/reward | Endpoint seed17/23 | Normalized AUC (%) seed17/23 |
|---|---:|---:|
| A0 sparse | 1 / 4 | 4.30 / 16.48 |
| A0 distance | 28 / 26 | 26.44 / 26.84 |
| A1 sparse | 18 / 35 | 14.44 / 19.70 |
| A1 distance | 20 / 30 | 26.20 / 28.00 |
| A2 sparse | 34 / 14 | 24.24 / 20.40 |
| A2 distance | 28 / 31 | 25.56 / 27.54 |
| SAC sparse | 70 / 74 | 41.00 / 46.04 |
| SAC distance | 42 / 46 | 29.08 / 35.52 |

Adapted IITK distance reward `2 exp(-3 d²)-1`, `d=2|dx|/25+|dy|/12`. All eight distance-trained policies reached goal-side wall in every final encounter; 548/549 conceded goals received positive shaped terminal reward. No training/final interceptions in these arms. SAC lost 28 pp in both seeds. The original bar could not retreat longitudinally, whereas enhanced keeper can; the transfer of reward design changed its incentives. **Rejected for official training on objective-alignment evidence**, not because distance-based information is inherently unusable. Do not equate shaped utility with prevention.

A2 preferred for well-defined bounded sample/preimage and sparse learning-curve area; A1 had higher mean and worst-seed endpoints. The choice was not proof A2 universally better. All arms used the same development bank, two seeds and deterministic endpoint; stochastic profiles secondary. Surrogate clip fraction is not physical action clipping. The archive includes raw means, SD, submitted/effective commands, derivatives and trajectories; use it rather than infer trajectories from terminal outcomes alone.

### 8.4 Sandbox B: optimization and retention

[Predeclared plan `3d7b2ca`](https://github.com/assortedsphinx6/football-1v1-rl/commit/3d7b2caf36cb9fd0363b6d97ad0d27d3de7d6630); reviewed [commit `61d81bd`](https://github.com/assortedsphinx6/football-1v1-rl/commit/61d81bd2d1df50a67ec59097177f9e754e3cbd29); `configs/m2_optimization_sandbox.json`. The eight new runs used two seeds at 102,400 interactions; A1/A2 controls reused. Source, configuration, ledger and notebook independently reconciled: 39,276 rows, 819,200 actual interactions, 208 scheduled summaries, 46,400 recorded Adam updates, zero target-KL stops. Codex reported 109 passing tests, local reloads and archived control profile parity; coordinator did not rerun all tests or reload binaries. Recovery after interruption showed all eight completed, no restarted or incomplete workers. Original 69 notebook cells preserved, 80 total; no saved errors, 33 executed code cells.

| Recipe | Distribution | Rollout | Epochs | Batch | Actor/value widths | Entropy | Clip | KL target |
|---|---|---:|---:|---:|---|---:|---:|---:|
| A2 control | Tanh sample | 128 | 4 | 64 | 32×32 | 0 | .2 | — |
| B1 | A2 | 2048 | 4 | 64 | 32×32 | 0 | .2 | — |
| B2 | A2 | 128 | 4 | 64 | 32×32 | .01 | .2 | — |
| B3 | A2 | 2048 | 10 | 256 | 128×128 | .01 | .05 | .03 |
| A1 control | Bounded mean | 128 | 4 | 64 | 32×32 | 0 | .2 | — |
| B4 | A1 | 2048 | 4 | 64 | 32×32 | 0 | .2 | — |

Shared learning rate .0003, gamma .99, GAE .95, sparse reward. B3 changes multiple factors and is not an isolated intervention. Selection criteria: fixed endpoint mean first, then worst seed, curve area, behavioral evidence and simplicity. Longer rollout B1 vs A2 changes collection/update schedule at same total interactions/Adam counts (about 46–47 completed episodes per 2,048 rollout versus about 2.9 per 128). This may improve useful diversity or retention; not proof of GAE failure. B4 longer rollout helps mean but hurts one seed. Entropy alone B2 reduces saturation markedly for seed23 yet inconsistent prevention; seed17 deteriorates. No causal claim from combined recipe.

| Recipe | Seed17 | Seed23 | Mean | Worst | Mean AUC (%) |
|---|---:|---:|---:|---:|---:|
| A1 | 18 | 35 | 26.5 | 18 | 17.07 |
| A2 | 34 | 14 | 24 | 14 | 22.32 |
| B1 | 35 | 49 | 42 | 35 | 35.40 |
| B2 | 24 | 28 | 26 | 24 | 20.58 |
| B3 | 39 | 45 | 42 | 39 | 37.48 |
| B4 | 46 | 26 | 36 | 26 | 30.94 |

B1 seed23 reached 61% at 81,920, then lost 24 previously successful scenarios and gained 12 at endpoint; 44 training interceptions (first at 25,113), endpoint 38 saves+11 interceptions, approach +3.19 m/s. B3 had no training/final interceptions in either seed, approach .86/.67 m/s, median release x22.37/22.53; stochastic endpoint rates 27/32/37 and 23/33/37% vs deterministic 39/45. B3 4,000 Adam steps/seed vs 6,400 others, small final KL .000434/.000410, surrogate clip .041846/.071240, critic EV .159565/.077292. Entropy check max errors approximately 3.83e-7/9.25e-7/1.50e-6 for value/derivatives; nonzero gradients reported. B2 seed23 saturation fell 93.9%→3.4%, entropy rose −4.20→.95 nats; performance 14→28%; seed17 34→24%. Historical timing sums across concurrent runs are process durations, not elapsed wall clock.

**Decision rationale:** B1 and B3 tied at mean 42%. B3 selected for better worst seed, AUC, lower loss of earlier scenario successes, and bounded transformed policy with explicit entropy. It was a deliberately conservative recipe selection before official test, not a conclusion that it discovers better pursuit than B1 or that width/clip/entropy alone caused improvement. Further exploratory tuning closed by owner after independent diagnostics. Neither B3 endpoint beat greedy/rush or sparse SAC. Do not reinterpret B3's selection as optimizing held-out results.

## 9. Independent PPO root-cause investigation — what was actually established

Original static report [shared chat](https://chatgpt.com/share/6b11a602-7334-83ea-a889-2b8b752a1d05), anchored at `18b8708`; original prompt recovered as `Pasted text(2).txt`. Investigations covered source, installed SB3, original IITK and course material: rollout likelihood, action preimages, repeated `learn` calls, masks and GAE, reward/discount horizon, state representation, symmetry, exploration/retention, critic and gradient quality, optimizer accounting, development-selection bias, and comparison fairness. The report did not find a critical static implementation defect. It proposed a bounded supervised capacity/reflection test and frozen-policy GAE diagnostic rather than another broad sweep. It is not a runtime certification.

### 9.1 Diagnostic artifact provenance (high-priority recovery item)

`independent-ppo-diagnostics-18b8708.zip`, 30,639,778 bytes, SHA-256 `b4159845116bf293f5de801296a717a96ca08bd95f4fc5c401cbeab357b8dd95`. Owner-held, not committed. Contains `handoff.md`, `commands.md`, `inventory.tsv`, tests, checkpoint verification, scripts, supervised dataset/fits, frozen-experience NPZ arrays, JSON analyses, figures and verification. Coordinator 01 historically verified CRC and all 37 size/SHA inventory entries, inspected scripts, independently recomputed split, supervised closed-loop counts, discounted returns, critic EV, reconstructed GAE and subset gradient cosines. Did **not** rerun test suite, train fitted actors, replay simulator or recompute network gradients from original weights. Original checkpoint binaries not in ZIP. This retirement reconstruction did not reopen the ZIP; these are historical reviewed findings recorded in the pinned TODO. Locate and preserve an owner-controlled copy before claiming access to raw evidence.

Reported runtime isolated detached checkout at `18b8708`; primary `61d81bd` clean, one Torch intra/inter-op and BLAS thread, Python 3.11.4, SB3 2.7.1, Gymnasium 1.2.2, Torch 2.9.1, NumPy 2.2.6. 65 targeted tests in 1.71 s (reported); diagnostic stages 18.87/14.65/12.69 s. Eight A2 sparse, A0 distance, A1 sparse and SAC distance checkpoints across seeds17/23 reproduced archived deterministic development outcomes, A2 stochastic profiles also reproduced. Weights/optimizer unchanged and 32 local inputs rehashed. No RL updates, final/held-out access, main modification or push reported. This does not certify the eight Sandbox B binaries or reproduce training on an independent machine. Initial diagnostic ledger mistakenly included ongoing tail in completed stats; corrected by filtering and separately counting tail transitions. No historical ledger rewrite.

### 9.2 Supervised actor capacity and reflection symmetry

10,051 observation/greedy-action-label pairs from 240 training-bank scenarios (greedy/stationary/random visitation 3,362/3,345/3,344). Split by scenario: 194 training IDs (8,067 pairs), 46 validation IDs (1,984), zero overlap. A2 tanh mean actor, fixed 50 epochs, Adam .001, batch256, widths32×32 or128×128; greedy labels on all observations. No RL fitting. Test on reused development bank; diagnostic weights forbidden as official initialization.

| Actor | Seed | Validation MSE | Effective action MSE | Dev prevention | Saves/intercepts | Approach m/s | Reflection L2 |
|---|---:|---:|---:|---:|---|---:|---:|
| Greedy | — | — | — | 81% | 54/27 | 3.76 | 0 |
| 32×32 | 17 | .00523 | .00361 | 75% | 56/19 | 3.69 | .025 |
| 32×32 | 23 | .00510 | .00365 | 78% | 57/21 | 3.69 | .026 |
| 128×128 | 17 | .00406 | .00225 | 73% | 54/19 | 3.70 | .016 |
| 128×128 | 23 | .00443 | .00260 | 71% | 52/19 | 3.68 | .018 |

Small actors can express strong greedy-like behavior. Larger models fit labels better but did not improve closed-loop results. Historical A2 RL reflection error .373/.555 vs small supervised .025/.026: asymmetric outputs despite symmetric task distribution; not proof asymmetry caused low prevention. Does not establish critic capacity, optimal memoryless policy, equality of optimization difficulty, or performance under new opponents. **Not formal M4 BC**: relabeled expert actions even on other policy's visited states, privileged labels and different protocol. Do not fold these diagnostic scores into official BC/IQL.

### 9.3 Frozen-policy GAE and critic diagnostics

512 distinct training-bank scenarios per archived A2 checkpoint, four subsets of 128 balanced direct/dribbling, reported no overlap with archived training IDs. 22,894 and 22,297 transitions. Seed17 106 saves/406 goals; seed23 76 saves/19 interceptions/417 goals; no truncation. Compare lambda=.95/.98/1 on identical frozen-policy trajectories; no weight updates. Pre-release EV vs realized discounted return .00356/.09089; unconditional MAE .487/.386, RMSE .657/.545. A realized stochastic continuation is not true expected value or counterfactual advantage. Low EV can reflect aleatoric variation and partial observability, not automatically broken critic.

GAE `A_t=sum_k (gamma lambda)^k delta_(t+k)`, `delta=r+gamma V(next)-V(current)`. With gamma=.99 and lambda=.95, product .9405; distant terminal residual attenuates, but an accurate value function propagates reward through intermediate TD residuals. Raw advantages do not directly set normalized gradient magnitude. Full-episode lambda=1 matched MC residual within 7.1e-7; coordinator recursions matched archived full and 128-step raw advantages within 1.3e-6. Reconstructed boundaries: 171/178 and 172/174 split episodes at 128; 10/11 and 10/10 at 2048. Historical training buffers/minibatches unavailable. Ratio-one unclipped gradient probes do not reconstruct later actual PPO updates.

| Mean reconstructed pre-release minibatch-normalized subset gradient cosine | lambda .95 | .98 | 1 |
|---|---:|---:|---:|
| A2 seed17 | .793 | .514 | .313 |
| A2 seed23 | .378 | .419 | .243 |

Longer lambda approaches realized residual but did not consistently improve subset agreement. Four subsets and two archived policies are not independent training replications, no uncertainty intervals. 128-step A2 reconstruction does not establish B3 training response at 2048. No intervention with different lambda was run; owner declined extra sandbox and kept .95. An earlier static proposal allowed a single conditional lambda test if evidence warranted, explicitly not authorized after reconciliation.

### 9.4 Historical causal interpretation and contradictory evidence

| Hypothesis | Historical support | Limitation / contradiction |
|---|---|---|
| Ineffective physical exploration | A0 almost constant clipped commands; A2 seed17 ≥1 m/s approach only 5% of pre-release decisions, seed23 87.4% but ~94% saturation and effective forward SD .095 vs .568 | A2/B1 PPO did find interception sometimes. Noise in Box does not directly measure movement. |
| Discovery versus retention | B1 seed23 peak61→49, 44 training interceptions; A2 seed23 53 training interceptions yet poor endpoint | No replay/gradient histories establish why useful experience was lost. |
| Sparse credit assignment | Early decisions have delayed terminal reward; critic early EV weak | Many saves exist; shaping did not consistently help; larger lambda agreement mixed. |
| Architecture too small | Possible expressivity concern originally | 32×32 supervised fits strongly; larger width alone not demonstrated beneficial. |
| Hidden opponent state and absolute feature representation | Real partial observability; repeated ball/attacker features and no explicit relative geometry | Strong observation-only heuristics and small fitted actors; not sufficient explanation of PPO/SAC gap. |
| Entropy and action saturation | B2 reduces saturation; SAC recovered with lower temperature | B2 improvement inconsistent; alpha not entropy; no isolated causal intervention. |
| Optimization and sample reuse | Longer rollout B1 improves A2 with matched work; SAC far more actor updates | B3 combined recipe; no equal-compute causal comparison; cannot infer one ingredient. |
| Symmetry | Historical RL actors asymmetric vs expert/supervised | Finite banks not exactly reflected; no intervention, no proof causal. |
| Implementation defect | Original legacy issues and practical action saturation justified audit | No critical shared simulator/buffer issue identified; tests and reload are not exhaustive proof. |

Historical overall assessment: discovery/retention and useful physical exploration more plausible than representational impossibility; weak critic and GAE remain plausible secondary contributors. Avoid treating these as resolved causal conclusions. Later official M3 ledgers add different evidence (seeds 0/1/2) and should be analyzed separately.

## 10. Calibration — evidence, assumptions and unresolved issues

### 10.1 Why and how calibration was introduced

V3 permitted a bounded parallel calibration workstream before official freeze. The intention was to sanity-check parameters independently of RL results, not fit parameters to force a stronger RL policy. Initial external-data literature report [shared chat](https://chatgpt.com/share/6b1192d8-ddf4-83e9-98bf-de431200dbe5) could not execute raw-data extraction in its research environment; referenced draft notebook unavailable. **Do not label that report itself empirical execution.** Mohzak's subsequent actual notebook superseded the inaccessible draft. User requested plausible empirical calibration with transparent provenance, no unnecessary realism expansion or algorithm tuning.

Data alternatives: [StatsBomb Open Data](https://github.com/hudl/open-data) event/freezeframe data for shot-time geometry and outcomes; [Metrica sample data](https://github.com/metrica-sports/sample-data) for time-synchronized tracking; SkillCorner broadcast-derived 10 Hz sample as possible fallback only. Shot-time positions are not reset observations or trajectories; endpoint is not intended aim. Real event/tracking data do not provide the action labels/reward transitions required for offline RL without validated reconstruction. No actual external-data RL training authorized.

### 10.2 Executed calibration

[Commit `89367a9`](https://github.com/assortedsphinx6/football-1v1-rl/commit/89367a9bedb4168ff569aceae57e87646e943779); `notebooks/05_data_calibration.ipynb` and `results/m2_data_calibration.json`; exactly two added files, simulator anchor `18b8708`, scope snapshot `27423f2`. Notebook 16 cells / nine executed code cells, no saved errors, reported computation 9.34 s not cold-download time. Coordinator reviewed extraction/tracking/sensitivity code and aggregate counts, not raw re-extraction or simulation rerun.

**StatsBomb:** revision `4b73468fc5b0f1950f9f66fada70ad3a4f9327cb`; complete 2022 men's and 2023 women's World Cup match lists (64 each), 3,172 shots (1,494/1,678), 165 one-on-one flags (85/80) with freeze frames and unique keeper positions; 90 open-play footed eligible (50/40). Provider annotation is not an independently verified geometric definition. Nominal .9144 m/yard conversion; affine 105m longitudinal alternative. All 19 goal endpoints x120. Outcomes: 19 goal, 38 saved, 24 off target, 1 blocked, 1 post, 1 saved off target, 2 saved to post, 4 wayward. These are conditional on observed shots, not attack encounters or an estimate of unforced misses.

| Population | n | Median longitudinal depth | Median radial | Median keeper depth | Within 8–12 m |
|---|---:|---:|---:|---:|---:|
| Open-play footed | 90 | 8.18 m | 13.65 m | 2.74 m | 37/90 |
| Within modeled segment | 62 | 8.64 | 12.44 | 4.25 | 30/62 |
| Central lane | 13 | 10.24 | 10.97 | 5.85 | 6/13 |
| Normal technique + endpoint height≤.30 m | 24 | 9.28 | 13.33 | 3.75 | 13/24 |

All eligible median absolute lateral offset10.65 m, goal-mouth angle18.80°. Central-lane subset (|lateral|≤5m) is more relevant but n=13. Low endpoint does not establish ground-only flight. Nominal/affine release-depth medians overall8.18/7.83 m and central10.24/9.80 m; difference insufficient to revise controlled 8–12 m range.

**Metrica:** revision `e706dd506b360d69d9d123d5b8026e7294b13996`, two matches, 25Hz, assumed105×68m. 48 shots screened, 17 keeper clips, 16 shooter tracks, six near-ball shooter clips. Five-frame smoothing median clip-median near-ball shooter speed3.41 m/s; max observed smoothed keeper speed4.40 m/s (also 11-frame smoothing reported). Keeper depth median1.78m at fixed −1.08s, not reset. Fourteen planar flight proxies median20.48 m/s; **zero verified ground-only flight clips**, no estimated acceleration cap. These are sanity scales, not population maxima or fitted distributions.

**Development-only sensitivity:** 2,600 episodes, 114,165 transitions, 4.50 s reported simulator compute; common 100 development IDs, no routine misses/truncations; empty goal 100/100 at each setting. Baseline rates matched earlier 35/29/81/75/56% for stationary/random/greedy/rush/angle. Post-equality, swept contact, forced horizon and deadline release fixtures reported.

| Keeper | dt .025 | dt .05 | dt .10 | reach .5m | .7m | .9m |
|---|---:|---:|---:|---:|---:|---:|
| Stationary | 36 | 35 | 35 | 30 | 35 | 41 |
| Greedy | 83 | 81 | 79 | 67 | 81 | 88 |
| Rush | 77 | 75 | 78 | 69 | 75 | 85 |
| Angle | 58 | 56 | 54 | 43 | 56 | 67 |

Timestep change also changes decision frequency, not a pure discretization convergence test. Random excluded from perturbations because sampling frequency changes. Reach matters substantially: greedy varies 67–88%, angle43–67%. Not an empirically fitted anatomical radius. The sensitivity was not RL-based parameter tuning or reserved evaluation.

### 10.3 Approval and unresolved caveats

Mohzak follow-up reported empty-directory download and hash check of 137 pinned files (131 StatsBomb+6 Metrica), all nine cells freshly executed, JSON regenerated byte-identical. Coordinator verified manifest inventory and that nondeterministic elapsed time omitted from JSON, but did not independently download/run or inspect independent logs. Same-author repeatability, not independent reproduction. Owner approved all defaults unchanged on Dec3 and accepted calibration/integration. No simulation code changes.

At retirement the remaining concerns were nominal vs measured venue scaling, selection conditioned on a shot (excludes pre-shot interceptions), small central/track subsets, absent reliable movement onset/acceleration/ground-only shot speed, reset conditions and reach as modeling choices, and attribution/terms/logo verification. Notebook contains source links/logo, but independent terms check was historically open. Do not infer these remain unresolved today without checking Coordinator 02/03 status. Calibration supports a plausible controlled central encounter; it cannot establish real football prevention, optimal strategy, real-world distribution or generalization.

## 11. Approved final development recipes and precise handoff gate

Owner-approved Dec3, **before M3:**

| Item | PPO B3 | SAC sparse |
|---|---|---|
| Implementation | `TransformedPPO`, `TransformedPolicy`, `LatentRolloutBuffer` | SB3 SAC `MlpPolicy`, replay buffer, twin critics |
| Width | actor and value each128×128 | 32×32 |
| LR / gamma | .0003 / .99 | .0003 / .99 |
| Experience | rollout2048, batch256, ten epochs | replay100,000, warmup512, batch64, train_freq1, gradient_steps1 |
| Advantage / target | GAE .95 | tau .005, target update interval1 |
| Entropy / policy constraint | transformed .01, ratio clip .05, target KL .03 | automatic entropy coefficient and target entropy |
| Other | vf_coef .5, max_grad_norm .5 | unchanged tested sparse recipe |

Shared sparse terminal reward, unchanged physics, preserve all five heuristics, mandatory independent generalization, conditional BC/IQL. Explicitly no additional GAE sandbox, no new reward variants, no mechanics change. The tested B3 configuration, not plain SB3 PPO, had to be used. **Important transition warning recovered from successor discussion:** the ordinary historical `python -m football_rl.training` entrypoint uses standard PPO. It was not the official B3 command. Coordinator 02 needed to supply explicit algorithm and policy class to shared `train_run()` and prepare a dedicated official config/runner. That was implemented later; this warning is historical, not a request to replace the present official runner.

Official design candidate at retirement: 204,800 transitions per algorithm/seed; three new policy seeds0/1/2; new explicit paired scenario-stream seeds; equal direct/dribbling mixture; deterministic dev evaluation at 0/every20,480 on 100 common scenarios; 500 independent direct, 500 dribbling and 500 adaptive per policy; fixed endpoints. Proposed quantities, not yet approved then. Exact final config freeze, regression/reload preflight, separate official training and final access authorization belonged to Coordinator 02. Historical M2 109-test suite was reported on reviewed branch, not rerun on merged checkout by Coordinator 01. Paired stream prefixes are matched by episode order but episode duration changes prefix length; no absolute promise of disjoint draws with replacement. Report actual optimizer counts (SB3 PPO `_n_updates` counts epochs, not Adam steps), wall time separately, sample efficiency vs compute, uncertainty across seeds and paired scenarios. Historical SAC 101,888 actor steps vs standard historical PPO6,400 at102,400 transitions; B3 only4,000. These are not current official M3 counters; do not interchange them.

## 12. Teammates, coordination and project-management decisions

Original A/B/C/D role plan (not assignments until approved): A shared environment, baselines and tests; B online RL; C offline dataset and BC/IQL; D evaluation, optional calibration and presentation. Shared dependency on one validated interface. Owner explicitly wanted incremental setup, not a simultaneous delegation producing incompatible code. ChatGPT was research/reasoning/review workspace; Codex primary implementation tool; GitHub single source of truth. Teammates read same scope and `AGENTS.md`, use isolated task branches and handoffs. Owner alone maintains `PROJECT_SCOPE.md`, `TODO.md` and ownership policy; no unapproved edits. No duplicating documentation or parallel trackers, no unnecessary Notion mirror. Prompt coding agents with objective, exact source/config/files, constraints, acceptance checks, actual tests and stop condition.

**Confirmed historical assignment:** Mohzak led empirical calibration, delivered and follow-up reviewed. **At Coordinator 01 retirement:** other two teammate roles (independent clean-checkout QA and presentation/visuals) proposed, not confirmed. Do not backdate later assignments. Coordinator 02 subsequently documented Konark QA and optional observation/causal-feature audit, Harley offline readiness/introductory assets and Mohzak calibration attribution/reactive opponent design as separate handoffs; these are successor-era, not Coordinator 01 accepted executions. Check latest actual teammate handoffs before assigning or duplicating work.

Original schedule: Dec1 M0/M1; Dec2–3 M2/pilots/freeze; Dec3–4 M3; Dec4 M4 feasibility gate; Dec5 freeze results/slides; Dec6 rehearsal; Dec7 presentation. Dates were targets, not promises. User preferences: technically precise, critical independent judgment rather than agreement; explicit decisions, alternatives, blockers and assumptions; rigorous negative results preserved; small number of controlled experiments; do not overwhelm with multiple implementation phases; review each checkpoint before next. User asked for readable human guideline plus exact Codex instructions. Visual demonstration useful but secondary to research. No goal to use all remaining time for extra models or tuning. At handoff report changed files, commands, source/version, tests actual outcomes, artifacts, deviations/blockers and next gate. Do not label proposed, implemented, tested, reviewed, integrated and officially evaluated as interchangeable.

## 13. Deferred investigations and rejected alternatives (historical inventory, not current plan)

This is a crosswalk of known ideas considered before retirement, to avoid repeating or mislabeling them. It is not a replacement for Coordinator 02's later [H1–H15/A01–A33 research register](https://github.com/assortedsphinx6/football-1v1-rl/blob/afcdc52669d4a47c05f938c8c381318adcbd15db/docs/handoffs/m3_failure_mode_investigation.md). Some later work may already address these; check current ledger. No newly authorized intervention here.

| Idea | Historical disposition | Reason or question to preserve |
|---|---|---|
| Full learning replication of original IITK environment | Optional/deferred | M0 mathematical fixtures sufficient for core; historical SAC performance unverifiable, old trainer difficult. Could be positive control separately. |
| Smurve repair or pregenerated curve bank; separate late reversal substitute | Discussed, not adopted | Legacy generator/global RNG and failure; v3 changed task, do not call substitute Smurve. |
| Randomized start/velocity | Adopted in enhanced task | Provide diversity without overengineering. |
| Separate shot, longitudinal keeper, bounded 2D motion | Adopted v3 | Create meaningful pre-shot/post-shot decision structure. |
| Fixed/direct, sinusoidal dribble, adaptive aiming | Adopted | Controlled mixture and reserved opponent mechanism. |
| Random attacker and extra opponents | Low-priority v2 proposals | Not necessary for core, no held-out tuning. |
| Learned attacker/self-play/multi-agent algorithms | Deferred | Nonstationarity/complexity; avoid changing core question. |
| Adaptive release timing, lateral evasion, state-dependent advance / reactive pursuit trade-offs | Future variant, not primary | Original adaptive attacker responds only at release; preserve causal timing distinction. Do not imply a tested optimal reactive strategy. |
| Reaction delay | Deferred | Requires explicit delay/action history state, fairness and new tests. |
| Horizontal dive/reach boost with commitment/recovery | Deferred | Must model activation/direction/timers; discontinuity complicates training; no dummy action dimension in core. |
| Vertical ball/air/dive, defender, rebounds, full match | Deferred | Complexity, data/physics, changes 1v1 construct. |
| DQN/TD3/DDPG, additional offline algorithms | Not minimum; not run in main M2 | Preserve course-focused methods; extra algorithms not a requirement. |
| Second demo quality mixture, learned-policy demos, larger dataset | Conditional historical E3 proposal | Start small (300 episodes, scale toward1500 only if useful), freeze same data and split by episode; no broad grid. Actual M4 later supersedes these proposals. |
| BC and IQL | Conditional in Coordinator 01; not yet executed then | Learn from fixed synthetic imperfect demonstrations, expectile V/twin Q and advantage-weighted bounded actor; no optimization environment steps. |
| Potential shaping | Executed, not adopted | Mixed PPO/SAC effects despite correct telescoping. |
| IITK adapted terminal distance | Executed, rejected | Close goals positive; retreat incentive in enhanced 2D. |
| Asymmetric goal penalty | Explicitly deferred/untested | Affine at gamma1 resolved binary returns; actual optimization effects unknown. |
| Different gamma | Discussed, untested | Discounted vs prevention ranking and time preference; no evidence requiring change. |
| Action parameterization A0/A1/A2 | Executed, A2 selected foundation | Separate raw clip, tanh saturation and actuator redundancy. |
| Longer rollouts, entropy, B3 combined recipe | Executed | B1 improves control, B2 mixed; B3 selected predeclared criterion; no single factor proof. |
| Higher lambda training intervention | Not executed; explicitly closed | Frozen diagnostic mixed; no causal mandate. |
| More capacity / supervised greedy-fit / symmetry | Supervised diagnostic executed, larger RL width part of B3 | Capacity weakened, asymmetry remains hypothesis; not formal BC. |
| Temporally coherent exploration / gSDE, parameter noise, alternative effective command representation | Research-relevant candidate mechanisms, no recorded execution | Useful physical state exploration vs independent step noise; distinguish historical analysis from any new proposed intervention. The complete original alternatives discussion is not recovered. |
| History-aware policy, relative geometry features, richer opponent state | Conceptually discussed limitations/possible future work | Interface held fixed; no recurrence/privileged info by default. |
| Critic/GAE, optimizer/gradient diagnostics and replay retention | Some frozen diagnostics executed; causal interventions unresolved | Need archived arrays or a separately approved design; do not reconstruct unavailable training minibatches. |
| Equal-compute comparison, crossed initialization/stream seeds | Scientific qualification / potential future design | Historical primary equal interactions; confounds seed and scenario variability. Not an official rerun mandate. |
| More external data, ground-shot tracking, measured reach and acceleration | Bounded checks executed, full biomechanics deferred | Small samples and shot-conditioned selection; no necessity for main results. |
| Independent clean machine reproduction | Desirable, not prerequisite absent concrete flaw | Historical source/ledger audit vs teammate-reported execution must remain distinct. |
| Extensive rendering / app / multiplayer | Rejected as core scope | Actual trajectory plots and one short replay sufficient. |

## 14. Exact retirement state and repository evidence map

### 14.1 Handoff at December 3 (not current)

M0/M1/M2 accepted. Owner gave explicit approvals for B3, sparse SAC, common gamma/reward, unchanged physics, closure of PPO tuning and integration. Training merge `da328778791388cd6f1ad95737ec6216472bc525`, calibration merge `3b813953ae37b1a74d0754a6c243dd03eb230903` (integrated implementation checkpoint). Both true two-parent merges via explicit Git trees, not PRs. Only overlap README resolved in favor of current main. Historical coordinator checked all105 tracked blobs/modes against premerge main `22bbc7f35c8dca74883c497e4c068600494a88d3` plus80 non-README training delta paths and two calibration files. No deletion or unexpected files; latest governance/CODEOWNERS retained; non-force expected-head update after validation. No branch deletion, source modifications beyond reviewed merges, fresh integrated runtime tests or official training/evaluation. Final documentation checkpoint **`a9b3bf94dad40ea7fea345ebc8e663fa54670b0c`**, explicitly named in the original successor prompt. Some earlier tracker paragraphs/checkboxes remained stale, notably a paragraph still saying calibration approval pending after owner had granted it. Retirement/current checkpoint and exact successor prompt take precedence over stale historical bullets.

Coordinator 02 inherited: (i) review integrated source and exact executable frozen M3 configuration; (ii) regression/reload preflight, paired new seeds, explicit approval; (iii) six matched official runs, final independent IID/adaptive evaluation only after separate authorization; (iv) M4 feasibility gate, frozen BC/IQL if approved; (v) figures, presentation, attribution, team handoffs. Do not restart those tasks now; Coordinator 02 completed/preserved M0–M4 per current baseline. The old emergency bootstrap was available if Coordinator 01 context became unreliable; planned retirement happened at M2 integration rather than emergency mid-work. GitHub supersedes stale project uploads, not vice versa.

### 14.2 Pinned historical commits

All links in this table point to repository history, not moving main. See also [retirement TODO](https://github.com/assortedsphinx6/football-1v1-rl/blob/a9b3bf94dad40ea7fea345ebc8e663fa54670b0c/TODO.md) for exact recorded evidence counts, artifact digests and known limitations.

| Evidence | Exact revision / link |
|---|---|
| IITK reference | [`c70199b72f7ac15f4c0ec2b45b736d41036eb08e`](https://github.com/Exploration-Lab/CS698R-Project-Penalty-Shot-Keeper-6/tree/c70199b72f7ac15f4c0ec2b45b736d41036eb08e) |
| Initial reference-first scope v2 | [`e223553b61aec05ed1e3979ee202efe73789c903`](https://github.com/assortedsphinx6/football-1v1-rl/blob/e223553b61aec05ed1e3979ee202efe73789c903/PROJECT_SCOPE.md) |
| v3 scope | [`559ddfade2baf4af96c2ec0d018cf6b9c391a83b`](https://github.com/assortedsphinx6/football-1v1-rl/blob/559ddfade2baf4af96c2ec0d018cf6b9c391a83b/PROJECT_SCOPE.md) |
| M1 review | [`210347fc6393a9a9e3b2c975d54969dddf7f8a45`](https://github.com/assortedsphinx6/football-1v1-rl/commit/210347fc6393a9a9e3b2c975d54969dddf7f8a45) |
| M0/M1 merge PR1 | [`3e30d261a9ac764133319a05e58d63b5bad7c6b4`](https://github.com/assortedsphinx6/football-1v1-rl/commit/3e30d261a9ac764133319a05e58d63b5bad7c6b4) |
| M2 initial readiness | [`60281b8347f10ee74b2778de6ee9de7efcbe850d`](https://github.com/assortedsphinx6/football-1v1-rl/tree/60281b8347f10ee74b2778de6ee9de7efcbe850d) |
| Extended seed17 diagnostic | [`6dfec52abb89f34f4f615ae59a498b58431b3a21`](https://github.com/assortedsphinx6/football-1v1-rl/tree/6dfec52abb89f34f4f615ae59a498b58431b3a21) |
| Sparse replication / potential reward | [`eb89a6d2393cf9d2344e38fee67dc97fee81bf87`](https://github.com/assortedsphinx6/football-1v1-rl/tree/eb89a6d2393cf9d2344e38fee67dc97fee81bf87) |
| Sandbox A and independent diagnostic anchor | [`18b870855580e843baacbf3b0bcae3225a37ed9e`](https://github.com/assortedsphinx6/football-1v1-rl/tree/18b870855580e843baacbf3b0bcae3225a37ed9e) |
| Sandbox B plan | [`3d7b2caf36cb9fd0363b6d97ad0d27d3de7d6630`](https://github.com/assortedsphinx6/football-1v1-rl/commit/3d7b2caf36cb9fd0363b6d97ad0d27d3de7d6630) |
| Sandbox B reviewed | [`61d81bd2d1df50a67ec59097177f9e754e3cbd29`](https://github.com/assortedsphinx6/football-1v1-rl/tree/61d81bd2d1df50a67ec59097177f9e754e3cbd29) |
| Calibration | [`89367a9bedb4168ff569aceae57e87646e943779`](https://github.com/assortedsphinx6/football-1v1-rl/tree/89367a9bedb4168ff569aceae57e87646e943779) |
| Prior governance | [`55aa3d9`](https://github.com/assortedsphinx6/football-1v1-rl/tree/55aa3d99d0a71e8531c1afcabf8c0ca765fd071b) |
| Training merge | [`da328778791388cd6f1ad95737ec6216472bc525`](https://github.com/assortedsphinx6/football-1v1-rl/commit/da328778791388cd6f1ad95737ec6216472bc525) |
| Calibration/implementation merge | [`3b813953ae37b1a74d0754a6c243dd03eb230903`](https://github.com/assortedsphinx6/football-1v1-rl/commit/3b813953ae37b1a74d0754a6c243dd03eb230903) |
| Final Coordinator 01 doc checkpoint | [`a9b3bf94dad40ea7fea345ebc8e663fa54670b0c`](https://github.com/assortedsphinx6/football-1v1-rl/tree/a9b3bf94dad40ea7fea345ebc8e663fa54670b0c) |
| Later M3 closure (Coordinator 02; boundary only) | [`615b96c9e4b75461eeb52b90728ebf2f0b1f9fe7`](https://github.com/assortedsphinx6/football-1v1-rl/tree/615b96c9e4b75461eeb52b90728ebf2f0b1f9fe7) |
| Later completed M0–M4 baseline (boundary only) | [`1c82861d5062ea5e2f39d749b05f37de68e16413`](https://github.com/assortedsphinx6/football-1v1-rl/blob/1c82861d5062ea5e2f39d749b05f37de68e16413/README.md) |

Historical branch names: `phase-a1-reference-audit`, `phase-m2-training-readiness`, `phase-m2-data-calibration` (calibration based on Sandbox A, not main). Do not assume these heads remain unchanged. Shared docs: `PROJECT_SCOPE.md`, `AGENTS.md`, `TODO.md`, `README.md`, `docs/RESEARCH_NOTES.md`, `docs/REPLICATION_AUDIT.md`. `CODEOWNERS`/owner policy preserved. Review exact current main before acting, not old branches/attachments.

### 14.3 Targeted evidence retrieval for Coordinator 03

| Need | Where to look first |
|---|---|
| Exact original equations, reference limitations, code links | `docs/REPLICATION_AUDIT.md` §§ dynamics, opponents, original experiments, minimal stack. |
| Why enhanced task and rejected alternatives | `docs/RESEARCH_NOTES.md`, versioned v2/v3 scopes. |
| M0/M1 evidence and correction | `notebooks/00_reference.ipynb`, `01_football_end_to_end.ipynb`, `results/m1_smoke.json`, `m1_episodes.csv`, retirement TODO Sandbox B correction. |
| Early learning curves, stochastic profiles, optimizer diagnostics | M2 readiness/diagnostic manifests above, archived `02_m2_readiness_archive.ipynb`, `results/m2_reward_sandbox/`, `results/m2_action_sandbox/`, Sandbox B tree at `61d81bd`. |
| Actual PPO action density, stored latent, actuator | `src/football_rl/ppo_actions.py`, `env.py`, `geometry.py`, `training.py`, `evaluation.py`, `opponents.py`; historical configs pinned at each sandbox. |
| GAE/capacity raw arrays and scripts | Owner-held independent ZIP and hash in §9, static report shared link; don't infer availability from Git. |
| Calibration details / sensitivity | `notebooks/05_data_calibration.ipynb`, `results/m2_data_calibration.json` at `89367a9`, retirement TODO detailed review and data hashes. |
| Official accepted results | Latest M3/M4 result directories, their verification manifests, official notebooks02/03/04, Coordinator 02 handoff. Do not mix with development scores. |
| New investigation scope | Latest owner-approved research register, not this historical deferred list. |

Other recovered sources not committed to Git: original `FINM33165_Penalty_Shot_Project_Scope.md` and `FINM33165_1v1_Football_Project_Scope.md`; original successor prompt `Pasted text(5).txt` and initial Coordinator 02 critical-path/freeze assessment `Pasted text(6).txt`. Filenames of pasted text are not globally unique; identify by content and project. The earlier independent PPO static prompt `Pasted text(2).txt` and calibration chat link are secondary provenance. Historical diagnostics ZIP is a high-value durability gap. Private course captions and course ZIP should remain private.

## 15. What may have been lost at the transition; implications for failure-mode investigation

1. **Rationale rather than decisions:** the user did not want a larger game, nor an RL win at any cost. The scope v2→v3 pivot was justified by reference mechanics and known greedy ceiling before official results. This matters when deciding whether feinting/evasion is a new experiment or an attempted rescue of an accepted baseline.
2. **Different failure regimes:** original PPO's saturated retreat and forward-left are not the same as B3's conservative positioning. Historical A2 and B1 did intercept; avoid claiming PPO cannot learn interception. SAC's successful historical seeds are evidence distinct from official seeds and share a reused dev bank. Historical short-pilot weakness does not establish long-run failure.
3. **Negative shaping results are mechanistically diagnostic:** one shaped PPO gain does not demonstrate sparsity alone caused failure; the distance reward's incentive pathology is direct evidence against that adaptation. The same terminal-distance term behaves differently when the keeper can move longitudinally.
4. **Capacity probe and frozen GAE constraints:** retrieve arrays if needed, but do not mistake an expert-relabel fit for official offline BC or frozen estimated gradient cosine for a causal training intervention. No GAE-lambda training test was authorized. The earlier ratio-one gradient proxy and realized returns have limited inferential scope. A bigger network was not a demonstrated solution; B3 bundled changes.
5. **Selection was predeclared, conservative and deadline-aware:** B1/B3 mean tie; B3 better worst seed/AUC, despite B1's proactive behavior. Do not rewrite pre-test criteria after seeing M3/M4. Historical M2 development bank reuse and unseparated policy/stream seeds limit causal attribution.
6. **Physics is a controlled abstraction:** reach strongly affects prevention; actual source target rule changes only after release. Before release direct/adaptive trajectories are identical conditional on the same latent physical draw. Different independent bank pre-shot interception rates cannot be caused by a rule that has not executed. Heuristics have explicit geometry/model knowledge, not future hidden aim. This informs a separate strategic interaction study.
7. **Optimizer work confounds comparisons:** historical SAC replay, policy objectives, architecture, entropy, batch sizes, update frequencies and varying encounter counts differ. Equal interaction budgets valid for the stated comparison, not equal compute. Use actual official counters now, not historical counts.
8. **Evidence integrity matters:** M1 attribution correction, incomplete tails, stale TODO statements, old ordinary PPO entrypoint, same-author vs independent rerun, and process-time versus elapsed-time distinctions are easy to forget. Preserve all original evidence, even failures. The official M3/M4 authorizations have been consumed; new investigations need separate approval, version and independent banks.

Post-handoff cross-check (not a Coordinator 01 result): the later accepted README at `1c82861` verifies all M0–M4 integrated. It records official mean IID/adaptive prevention PPO34.17/0%, SAC53.37/10.40%, BC58.33/12.07%, IQL55.67/11.93%; rush/greedy strongest. This record does not reevaluate these outcomes, and they do not retroactively change historical choices. The later failure-mode register has 15 hypotheses and 33 actions; the next coordinator should reconcile this historical crosswalk against that register, not duplicate experiments.

## 16. Recovery completeness, limitations and non-actions

This reconstruction used available project conversation excerpts, targeted prior-context retrieval, reopened original v1/v2 attachments and the exact Coordinator 02 prompt, professor captions, the pinned v2/v3 and retirement TODO/governance, and source/experiment evidence available from the previous independent M3 audit in this conversation. It also reopened the later baseline README to avoid stale-status claims. The historical TODO contains much richer evidence than the original uploaded project TODO snapshot. Exact dates, metrics, approvals and commit IDs are preserved where documented. No new experiments were executed in preparing this record.

**Not recoverable or not directly inspected in this reconstruction:**

- The entire original Coordinator 01 chat transcript, exact wording of all prompts/replies and exhaustive sequence of every intermediate suggestion. Prior-context retrieval recovered excerpts, not a full export. In particular, exact detailed alternative-sport ranking and all initial pre-IITK topic ideas are unavailable. The original user decision and named sports are recovered, not invented. No claim that every brainstorm is represented here.
- The owner-held independent PPO diagnostic ZIP and original local checkpoint binaries, full historical action/gradient/replay traces, any uncommitted terminal logs, and the original unavailable calibration draft. The ZIP's historical verification record is strong, but its bytes were not accessed here. A future investigation requiring raw tensors must obtain the actual ZIP; no claim of current independent reproduction.
- Full shared-chat reports behind the historical links, all historical individual M2 manifest/ledger files, and every commit/tree were not independently reopened/recomputed in this retirement turn. Source-grounded summaries rely on the pinned coordinator evidence and earlier review; the historic 105-blob verification is not a new Git-tree audit. The original report/slides conclusions are sourced from the reviewed replication audit, not a new execution of the historical trainer.
- Exact unrecorded oral/offline team conversations, team acceptance timestamps, owner approvals outside retrieved record, and any professor feedback to this specific project. Do not infer them.
- Current unresolved teammate assignments, calibration citation/attribution, and newly authorized failure-mode actions are Coordinator 02/03 state, not reconstructed from the old tracker. The later baseline README was checked; no attempt to replace the current tracker or verify every later milestone artifact.

**Decisions made for this document:** I used `a9b3bf9` as the authoritative historical retirement anchor because the original successor prompt explicitly names it; earlier `3b81395` is the implementation merge, not the final documentation checkpoint. I treated stale in-document paragraphs as historical and distinguished historical executed facts from later accepted status. I organized the material by scientific decisions and evidence rather than duplicating the entire TODO; the deferred register is an inventory, not a newly authorized experimental plan. I included later README results only to establish the status boundary.

**No modifications or execution:** No repository writes, merges, pushes, TODO changes, simulations, training, evaluation, data generation, or checkpoint reloads were performed for this retirement document. Only read-only retrieval and authoring of this standalone Markdown file. Historical execution and numerical checks above are explicitly attributed to the original coordinator/agents/teammates or earlier audit.

---

### Closing instruction to Master Coordinator 03

Use the accepted M0–M4 baseline and Coordinator 02's actual retirement record as the current starting point. Use this document for why those methods, constraints and diagnostics came to exist. Retrieve missing raw evidence only where it matters, test hypotheses in a separately authorized isolated research protocol, preserve negative outcomes and original definitions, and avoid confusing a plausible explanation with a demonstrated cause. The historical project's success criterion was a rigorous, explainable experiment—not an obligation for reinforcement learning to defeat a strong geometric controller.
