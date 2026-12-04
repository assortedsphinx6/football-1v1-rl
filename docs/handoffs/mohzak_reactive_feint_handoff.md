# Mohzak — Reactive Feint v1: research handoff and staged execution contract

**The Art of the Finish | FINM 33165, University of Chicago**  
**Issued:** December 4, 2026 | **Presentation:** December 7, 3 PM Chicago (10 minutes + 5 minutes Q&A)  
**Status:** proposed separate exploratory investigation. Design-only first checkpoint; no new simulator execution or implementation approval is implied by this document.

## 1. Assignment and priority

We want to investigate whether an attacker can intentionally induce goalkeeper commitment toward one direction and then exploit the keeper's limited acceleration by changing direction. This is a specific adversarial sequential-decision problem, not an attempt to make reinforcement learning win a benchmark.

Your existing calibration communication and attribution assignment remains important and takes priority if unfinished. Send its current status, branch SHA and slide/reference deliverables first. The original assignment is [docs/handoffs/mohzak_calibration_handoff.md](https://github.com/assortedsphinx6/football-1v1-rl/blob/615b96c9e4b75461eeb52b90728ebf2f0b1f9fe7/docs/handoffs/mohzak_calibration_handoff.md). Do not rerun completed calibration.

The new assignment focuses on **one** extension, Reactive Feint v1. It replaces the earlier optional reactive-shot-timing design direction for this investigation; do not combine the mechanisms. The original M3 results remain authoritative regardless of the outcome. M4 BC/IQL is being handled separately by the owner; do not modify or depend on that workstream.

**Immediate action:** read this file and the pinned sources, assess the proposal against the actual code, resolve the specific design ambiguities below, publish the Gate A design handoff, then stop. Subsequent gates are contingent on explicit owner approval following coordinator review. No requirement to finish a new experiment before the presentation. If a credible pilot cannot be completed without risking the primary deliverables, report a reasoned deferral.

## 2. Repository and exact sources

Repository: [assortedsphinx6/football-1v1-rl](https://github.com/assortedsphinx6/football-1v1-rl). Current accepted M3 main checkpoint: `615b96c9e4b75461eeb52b90728ebf2f0b1f9fe7` ([tree](https://github.com/assortedsphinx6/football-1v1-rl/tree/615b96c9e4b75461eeb52b90728ebf2f0b1f9fe7)). Use this exact checkpoint for the proposed mechanism, not the old M2 checkout and not the M4 branch. Verify current main before starting; report unexpected changes. Read latest main governance as well. `PROJECT_SCOPE.md` is binding; only the owner approves changes. This handoff is a proposal, not a scope override.

| Read at the pinned commit | Why |
|---|---|
| [PROJECT_SCOPE.md](https://github.com/assortedsphinx6/football-1v1-rl/blob/615b96c9e4b75461eeb52b90728ebf2f0b1f9fe7/PROJECT_SCOPE.md), [AGENTS.md](https://github.com/assortedsphinx6/football-1v1-rl/blob/615b96c9e4b75461eeb52b90728ebf2f0b1f9fe7/AGENTS.md), [TODO.md](https://github.com/assortedsphinx6/football-1v1-rl/blob/615b96c9e4b75461eeb52b90728ebf2f0b1f9fe7/TODO.md), README.md | Governance, constraints, current gates |
| `docs/RESEARCH_NOTES.md`, `docs/REPLICATION_AUDIT.md` | Historical decisions and reference comparison; old audit is not current physics contract |
| [env.py](https://github.com/assortedsphinx6/football-1v1-rl/blob/615b96c9e4b75461eeb52b90728ebf2f0b1f9fe7/src/football_rl/env.py), [opponents.py](https://github.com/assortedsphinx6/football-1v1-rl/blob/615b96c9e4b75461eeb52b90728ebf2f0b1f9fe7/src/football_rl/opponents.py), `src/football_rl/config.py`, `geometry.py` (same directory) | State, opponent policy, release, actuator, chronological collision handling |
| [evaluation.py](https://github.com/assortedsphinx6/football-1v1-rl/blob/615b96c9e4b75461eeb52b90728ebf2f0b1f9fe7/src/football_rl/evaluation.py), `src/football_rl/training.py`, `official.py` | Existing heuristics, observation-only interface, RNG, evaluation and metric conventions |
| [configs/m3_official.json](https://github.com/assortedsphinx6/football-1v1-rl/blob/615b96c9e4b75461eeb52b90728ebf2f0b1f9fe7/configs/m3_official.json), `tests/`, dependency declarations | Frozen parameters, regression fixtures, reproducible toolchain |
| [results/m3_final/verification.md](https://github.com/assortedsphinx6/football-1v1-rl/blob/615b96c9e4b75461eeb52b90728ebf2f0b1f9fe7/results/m3_final/verification.md), `results/m3_official/verification.md`, `notebooks/02_online_learning.ipynb`, `notebooks/03_evaluation.ipynb` | Existing results; read saved outputs only, do not reexecute |
| `notebooks/05_data_calibration.ipynb`, `results/m2_data_calibration.json` | Physical assumptions and calibration limitations |
| [Original IIT Kanpur project](https://github.com/Exploration-Lab/CS698R-Project-Penalty-Shot-Keeper-6) | Reference project, not a replacement implementation |

### Independent research supplied by the coordinator

- [Strategic interaction investigation and deception follow-up](https://chatgpt.com/share/6b1300e0-b848-83ea-921b-4e761122c5c7): initial report recommends reactive release as the simplest extension; the follow-up addendum recommends commitment-conditioned feinting instead for its deeper strategic mechanism. The addendum is the basis of this handoff. Both are theoretical; neither executed new simulations.
- [Online RL failure audit](https://chatgpt.com/share/6b1300eb-580c-83e9-a0e4-2af73e4c01de): sparse strategic exploration, capacity diagnostic, SAC temperature and replay hypotheses, observed interception discovery, compute qualification. No causal proof that any one mechanism caused M3 performance.
- Relevant literature: [McDonald et al. (2019), competitive dynamic-game directional changes](https://www.nature.com/articles/s41467-019-09789-4); [Shafizadeh et al., elite goalkeeper 1v1 relative-motion constraints](https://pubmed.ncbi.nlm.nih.gov/26652039/). The addendum also discusses Wright and Jackson (2014), *Deceptive Body Movements Reverse Spatial Cueing in Soccer*. Verify exact bibliographic details before citing. These motivate the mechanism, not numerical calibration of thresholds.

The essential research content is restated below so that access to the shared conversations is not a prerequisite. If a shared link is unavailable, state that in the report; request the original text only if needed. Do not copy private course materials or raw external tracking data into the repository.

## 3. Why we are doing this

The enhanced simulator is a stylized 1v1 football finishing task (not realistic biomechanics or a conventional penalty shootout). The keeper can intercept the ball during possession or save a shot after release. Attackers are scripted: direct travels straight, dribbling follows a seeded sinusoidal heading, and held-out adaptive travels straight then selects the least-covered of five legal shot targets using current keeper position. None changes pre-shot approach or release timing in response to the keeper. The attacker cannot steer a released shot.

M3 completed six runs (PPO/SAC, three seeds each, 204,800 transitions per run) and a single authorized final evaluation of 16,500 resolved encounters. Final IID has 1,000 scenarios per policy; held-out adaptive has 500. Selected existing prevention results:

| Keeper | IID | Adaptive | Adaptive interceptions |
|---|---:|---:|---:|
| Rush | 84.0% | 42.0% | 134/500 |
| Greedy | 73.9% | 34.2% | 133/500 |
| SAC seed 1 | 72.4% | 27.2% | 103/500 |
| SAC mean | 53.37% | 10.40% | 115 across 3 policies |
| Angle-aware | 54.3% | 0.8% | 0/500 |
| PPO mean | 34.17% | 0.0% | 0 across 3 policies |
| Stationary | 24.6% | 0.0% | 0/500 |
| Random | 27.3% | 0.0% | 0/500 |

SAC seed 1 recorded 464 training interceptions, while all three PPO runs recorded none. The strongest learned policy's adaptive successes were predominantly interceptions (103/136). This shows the value of proactive behavior against these particular opponents; it does not prove that charging is universally optimal or that replay caused strategy discovery. The heuristics remain strongest overall. Direct/adaptive banks have different scenario IDs, so observed rate differences do not isolate aim causally. Do not claim a new feint was already demonstrated by M3 or replace M3's negative findings.

Our question is: **can an attacker induce and exploit an opponent's directional commitment, making it valuable for a goalkeeper to balance pursuit against preserving maneuverability?** A successful experiment can find that rush still wins, that a simple cautious policy is better, that feinting has no material effect, or that the proposed mechanism rarely activates. All are legitimate outcomes.

## 4. Frozen physics and interface

Use the actual M3 config as the authority. Numerical summary:

- Field 25 m long, 24 m wide; goal width 7.32 m, goal plane x=25; keeper starts (23.5,0), longitudinal bounds [13,24.5] m, lateral bounds ±12 m.
- Timestep h=0.05 s, keeper speed ≤4.5 m/s, Euclidean free acceleration ≤8 m/s² (velocity change ≤0.4 m/s per full step), contact radius R=0.7 m. Wall reaction can remove outward velocity. Use shared actuator, not a duplicated physics engine.
- Attacker starts 14–20 m from goal, y in ±5 m; dribble speed 3–6 m/s; nominal release 8–12 m from goal or forced deadline 5 s; shot speed 15–25 m/s, target y within ±3.4 m; horizon 8 s.
- Observation: 14 normalized float32 components, attacker/keeper/ball positions and velocities, possession/flight phase and time. Keeper action: 2D Box [-1,1], requested velocity, radially capped and acceleration constrained. No new keeper features/actions, no access to intent or future opponent variables for keepers.
- Reward: +1 interception/save/miss, −1 goal, zero ongoing/truncation; gamma .99 if any future learning is separately approved. Retain current event order, including contact at start of step before release and swept contact vs goal crossing. Preserve terminal/truncation distinctions.
- Preserve all five original keeper factories exactly. Greedy chases ball; rush uses a velocity lead of up to 1 s; rush and angle-aware use the same post-shot forecast search. Neither is weakened for the new study.

Important integration issue: `FootballEnv.step` currently calls `Steering.velocity(time, y, speed, half_width, dt)` for sinusoidal motion, which does not see keeper state. `FootballEnv.reset` recognizes existing named opponents/banks. A stateful feint is not merely a config toggle. Propose the smallest opt-in steering seam using pre-step state, or a genuinely shared-dynamics extension. Do not fork/copy `step`, `keeper_motion`, collision or reward logic. No change to defaults, legacy RNG draws, old bank definitions or M3 behavior. If preserving these contracts requires a larger redesign, stop and recommend deferral. At Gate A, specify exact files, functions, and how the opt-in seam would be tested; no edits to implementation yet.

## 5. Candidate mechanism — to be frozen at Gate A

All values below are research proposals from the independent addendum, not empirically fitted parameters or approved implementation settings. The coordinator will review your exact executable specification before authorizing changes. Do not tune against known M3 outcomes.

### 5.1 Physical motivation

For a keeper with lateral velocity v_y, continuous braking time = |v_y|/8 and braking displacement = v_y²/16. At 4 m/s this is 0.5 s and 1 m, larger than R. For the actual semi-implicit integration, away from walls and given initial positive lateral velocity v_y, the signed minimum displacement after n steps is

`n*h*v_y - 8*h^2*n*(n+1)/2`.

At v_y=4 and n=10 this is 0.9 m. This is a useful lower bound, not an observed trajectory. The addendum supplies a hypothetical example (attacker (11,0), keeper (15.2,0), attacker speed 4.5, heading +0.35, keeper velocity (-2,+4), release depth 8 m) where a bounded turn of −1.5 rad/s avoids contact for the next 0.4 s under interior assumptions. It does not establish reachability of that starting state, improvement over genuine continuation, or scoring success. Verify the analytic arithmetic independently if using it in your report.

### 5.2 Bounded motion and memory

Maintain constant sampled dribble speed v_A and a scalar heading theta, initially 0. Candidate heading amplitude theta_b=0.35 rad (~20 degrees), maximum turn rate omega=min(1.5,8/v_A) rad/s. Each full step:

```
theta_next = theta + clip(theta_target-theta, -omega*h, +omega*h)
v_A_next = v_A * [cos(theta_next), sin(theta_next)]
```

Positive forward motion and bounded heading must hold. The Euclidean velocity difference is at most 2*v_A*sin(|delta_theta|/2) <= 8*h. Ensure the actual implementation does not undermine this via lateral clipping or mismatched initial velocity. Existing sinusoidal steering has a boundary margin that can change velocity before a wall is reached; a separate bounded-heading rule must explicitly demonstrate its boundary behavior, not assume the margin alone proves acceleration compliance. Keep all shared physics unchanged. Propose a conservative no-wall eligibility condition (addendum: |y_B|+v_A*sin(theta_b)*(5-t) <= 11.9); verify this against actual per-step displacement and any clipping. Document partial-step/event snapshot conventions.

Opponent-only memory: mode (approach/bait/reverse/continue), heading, seeded bait sign sigma in {-1,+1}, latent intent, bait-onset time/step and keeper lateral velocity at onset. Reset every episode; no state leaks between paired conditions. Use deterministic independent RNG derivation from the physical scenario ID and frozen stream tag, without modifying `Scenario.from_id`. Bait signs shared across conditions; genuine and feint branches are identical up to a potential reversal. Intent is not exposed to keeper. A future learner might face a 50/50 hidden intent mixture, but no such training is authorized now.

### 5.3 State machine

Define d=norm(K−B), closing speed c=(K−B)·(v_A−v_K)/d, estimated contact time T_C=(d−R)/c when c>0, remaining dribble lower bound T_available=max(0,min((25−x_B−D_release)/v_A,5−t)). Handle d=0, contact at start and c<=0 explicitly. Use current pre-step position/velocity only; no peek at the next keeper command or at future rollout outcomes.

Candidate initial bait eligibility: keeper ahead in x, d<=11 m, c>=1 m/s, T_C in [0.65,2.0] s, T_available>=0.65 s, and wall safety. At first eligible step, record keeper velocity and onset, then steer toward sigma*theta_b. Otherwise continue straight. No bait after shot/contact/deadline.

A reactive reversal may occur at most once, after the bait heading has reached sigma*theta>=0.9*theta_b, when:

- signed lateral commitment sigma*v_K,y >= 1.5 m/s;
- incremental commitment sigma*(v_K,y − v_K,y_at_bait) >= 0.8 m/s;
- closing speed c>=1 m/s and forward rush −v_K,x>=1 m/s.

On reversal, target −sigma*theta_b, bounded by omega; maintain target through release. Genuine continuation holds +sigma*theta_b. If commitment never occurs, continue the genuine heading rather than oscillating. Contact/release takes priority and may interrupt any mode.

**Resolve in Gate A:** the addendum does not fully specify when the bait waiting window expires, whether remaining time/contact eligibility is checked again when reversing, what happens if the keeper passes the attacker, or the precise discrete timing of the A2 switch. Recommend one finite waiting rule with integer step convention and no post-hoc tuning. At maximum dribble speed the turn-rate cap is 8/6 rad/s, so the full angular excursion 1.05 rad needs about 0.79 s before discrete rounding, already longer than the initial 0.65 s eligibility. A short release window is the primary feasibility risk. Do not automatically delay mandatory shots to manufacture feints. Explain if you recommend changing any proposal, with a physical rationale before seeing outcomes.

## 6. Controlled feasibility experiment (proposal only)

Keep same physical scenario, target rule, speeds, release threshold and all physics across five conditions. For the initial study recommend the presampled scenario target in **every** condition (including A0) to isolate approach changes from adaptive aiming. This is a coordinator recommendation, not an original addendum requirement; review and freeze it explicitly. Do not introduce reactive timing. Use these ablations of a single mechanism:

| ID | Attacker condition | Purpose |
|---|---|---|
| A0 | Straight | No bait reference |
| A1 | Bait then genuine continuation | Effect of bait geometry/induced response |
| A2 | Same bait, predetermined reversal after 0.4 s (8 full steps) if still in possession | Direction switch without commitment-conditioned timing |
| A3 | No bait; one bounded cut away from existing sufficiently committed lateral keeper momentum | Reactive evasion without deliberate induction |
| A4 | Same bait, then commitment-conditioned reversal if triggered | Intended feint mechanism |

For A3, define the exact commitment threshold, sign, onset and remaining-time safeguards and compare them fairly to A4; the incremental-from-bait condition cannot directly apply without bait. For A2, explicitly choose timing origin and expiry without consulting observed performance. A4 may fail to reverse; keep every assigned episode in the denominator. A1/A2/A4 must have identical pre-divergence trajectories for the same keeper and scenario; prove that by fixture before any pilot. Equalize all nuisance random draws. A4 vs A2 and A4 vs A3 compare complete policy rules, not magically isolated timing or bait effects when activation rates differ. State this qualification.

Keeper population: original stationary, random, greedy, rush and angle-aware, plus one proposed cautious-pursuit comparator. Cautious comparator reuses rush's pre-shot target with a cap on requested speed based on braking distance, candidate `min(4.5, sqrt(2*8*max(d−1.4,0)))`, and optional lateral requested-velocity cap sqrt(2*8*0.7)≈3.35 m/s; same post-shot forecast. Resolve whether d is ball distance or target distance and ensure the controller does not simply stall at d=1.4 (> contact radius) without justification. Specify exact implementation before outcomes, including phase transition and acceleration handling; no instantaneous clipping of actual velocity. It is not an optimal controller. Do not weaken any original keeper or add a new learning algorithm. If the comparator is scientifically dubious, explain and propose a single defensible alternative before Gate B.

### Hypotheses and contrasts

1. Baiting increases signed lateral keeper commitment relative to the matched straight approach.
2. Commitment-conditioned reversal may improve attacker scoring relative to a timed reversal or no-bait reactive cut.
3. Susceptibility depends on goalkeeper control strategy; an aggressive keeper need not lose in absolute terms.
4. Braking displacement, separation and closing speed help explain successful evasions; descriptive association is not causal proof of momentum mediation.

Primary outcome is goal prevention / actual goals on all assigned encounters. Separately report interceptions, saves, misses, truncations, conditional shot-save rate (selection caveat) and resolved returns. For each keeper use paired A4−A2 and A4−A3 goal-rate differences; A1−A0 induction/geometry contrast; rush vs cautious or angle interaction contrast. Propose a primary contrast and predeclared materiality (addendum suggests 5 pp as illustrative, not an acceptance condition). Report paired scenario-level uncertainty conditional on fixed policies; no cherry-picking or significance claims from multiple exploratory comparisons. No RL win condition.

### Scenario isolation and budgets

Original banks are train [1,000,000,901,000,000), development [910,000,000,910,000,100), final IID [920,000,000,920,001,000), held-out [930,000,000,930,000,500). They are forbidden for this workstream. Do not use the M4 dataset, M4 smoke IDs or M3 checkpoints. Propose a new disjoint bank namespace outside all original ranges and verify against enumerated historical IDs and any other team branch; disclose incomplete historical coverage. Candidate ranges to reserve **only after approval**: [940,000,000,940,000,200) for a 200-scenario diagnostic bank and [940,001,000,940,001,400) for a 400-scenario follow-up. IDs are seeds, same underlying physical scenarios across all five conditions and six keepers; no parity-based opponent remapping. Do not draw/instantiate these IDs in Gate A or before authorized pilot.

- Initial development-only diagnostic: 200 paired scenarios × 5 conditions × 6 keepers = at most 6,000 encounters.
- Optional follow-up on fresh scenarios: 400 × 5 × 6 = at most 12,000 more. Separate authorization only, after mechanism and code review. Total maximum 18,000, not automatic.
- Zero neural-network training. Historical M3 evaluation processed 16,500 encounters in about 113 recorded seconds; this is merely a throughput reference. Development, testing, logging and review dominate cost. Measure actual timing if approved. No promised runtime.

Do not run a new PPO/SAC comparison before the presentation. If later justified, a genuinely matched two-condition, two-algorithm, three-seed experiment would require twelve fresh training runs and separate independent evaluation; not in this assignment.

## 7. Review gates — stop at each gate

### Gate A: design/source audit (only currently requested work)

1. Read governing docs and pinned source; identify actual integration seam, data/interface dependencies and exact proposed changed files. Confirm clean checkout and branch base; inspect existing teammate branches for conflicts.
2. Resolve all open decisions in sections 5–6. Provide exact state machine pseudocode, RNG tag/seeds, bank proposal, target rule, comparator, logging schema, test fixtures, hypotheses, primary contrasts, activation criteria and cost estimate. Include at least one hand-derived trajectory/bound and an explicit possible negative result. No environment construction, rollout, dataset, code/config/test additions or training at this gate.
3. Publish the living Markdown report described in section 8 on a dedicated branch, and stop. Ask for approval of both the variant and implementation/preflight scope. The owner must authorize any required scope revision; you must not edit governance yourself.

### Gate B: isolated implementation + mechanical preflight (requires new explicit approval)

Minimal opt-in shared dynamics integration; exact new module/config/test/runner list as approved. Existing default M3 behavior and old test fixtures preserved. Tests must cover:

- Configuration and default path unchanged, original numerical trajectory regression on authorized nonreserved fixtures; never run broad suites that inadvertently train or access restricted banks. List exact permitted tests and any skipped ones/reasons. Preserve old source fingerprints and verify no unintended changes.
- Seeded reset, one-reversal limit, deterministic same-seed replay, mirrored left/right behavior, genuine/feint equality until divergence, no future action access, correct finite time windows, phase transitions, hidden intent not in obs.
- Constant dribble speed, legal heading/rate and acceleration, positive forward motion, safe boundary handling, original 14/2 contract, no new observation information, no teleports, forced shot and unchanged target/deadline, permanent independent flight, chronological contact/goal event and reward consistency.
- Synthetic/manual fixtures for no commitment, already moving at onset, committed response, too late to reverse, near contact, wall guard, expiry, passer state, release interruption and empty-goal sanity. Explicitly distinguish numerical fixtures from empirical findings.
- Any empirical smoke needs its own exact nonofficial ID/encounter cap in the approval. Exclude smoke IDs from later banks. No hidden performance sweep. Report exact test names, outcomes, commands, hashes and evidence; stop for review before pilot.

### Gate C: 200-scenario diagnostic pilot (requires separate approval after Gate B)

Execute exactly the approved 6,000-encounter plan once, with fresh paths, matched IDs, and recorded actual budgets. Require mechanical validity first. Proposed minimum activation checks (freeze exact definitions in Gate A):

- Bait initiated in >=20% of assigned encounters against pursuit-oriented keepers (report each keeper).
- Commitment-triggered A4 reversal in >=10% of assigned encounters against at least one pursuit-oriented keeper.
- Among triggered reversals, >=50% cross zero heading before release or termination; separately report interruption/contact.
- Genuine continuation remains viable; trigger frequency varies across keepers rather than degenerating into fixed-time movement.
- No unexplained miss, timeout or invalid observation; no physical-constraint or bank violations.

These are information/activation criteria, not desired score rankings. Failure is a reportable finding; no automatic threshold tuning, release-delay changes, bank expansion or rerun. If a fix is needed, report exact failure and seek new approval. Preserve all failed attempts. Stop and return Gate C evidence even if the mechanism is promising.

### Gate D: independent development-only assessment (optional, new approval)

Only if the pilot confirms nontrivial activation and is mechanically valid, freeze the exact variant and analysis before the fresh 400-scenario bank. If Gate C motivated a design change, disclose it, retest under new bounded approval, and freeze before accessing Gate D. The follow-up bank is not for tuning. Evaluate the approved 12,000 encounters at most, retain all assigned outcomes. Check whether induction, exploitation and strategic value are jointly supported. A paired 5 pp contrast is not inherently statistically significant; report precision and actual discordant counts. No claims about training, learned policy superiority, or a pristine confirmatory benchmark; this is a separate exploratory extension motivated by known M3 results.

### Gate E: conclusion and presentation handoff

Recommend one of: stop/defer (mechanism infeasible or no traction), stop after heuristic-only mechanism evidence, or propose future RL research under a separate contract. If evidence arrives before the Dec 5 freeze and fits the 10-minute presentation, provide at most one clear optional exploratory/backup slide with actual numbers or labeled analytical diagram. The core project and exam/rehearsal schedule take precedence. No new official learning runs, checkpoint evaluation, scope change or main merge at this gate.

## 8. Required living Markdown report and evidence

Create one coherent file named **`results/reactive_feint_v1/REACTIVE_FEINT_HANDOFF.md`** on the dedicated research branch. It is the primary document for the coordinator to review. Do not create scattered notes or bury decisions only in a coding-agent chat. Keep it current, self-contained, link to exact source files and compact raw evidence; distinguish planned, implemented, tested and validated. Start at Gate A with the following headings; leave future sections explicitly `NOT AUTHORIZED / NOT EXECUTED` until appropriate.

1. **Executive decision / current gate:** GO / CONDITIONAL GO / NO-GO, what is being requested now, blockers, deadlines, calibration handoff status.
2. **Provenance and boundaries:** base SHA, branch, latest remote SHA, governance checked, clean checkout, actual files read with line references, known evidence/access limits. Link both independent research reports; specify any disagreements. Commit SHA of report can be supplied in accompanying message rather than self-referential embedded hash.
3. **Scientific motivation and hypothesis:** why this differs from reactive shot timing, open-loop zigzag, simple reactive avoidance; what M3 actually establishes; causal and ecological limitations.
4. **Executable design:** equations/pseudocode, exact trigger and expiry precedence, modes, all constants/units, seed derivations, boundary policy, target/timing rule, comparator, state/obs/action/reward contract, integration seam and file changes. Provide a table of accepted vs amended proposals with justification. Include a worked numerical fixture and null interpretation.
5. **Experimental registration:** exact bank ranges, planned IDs or deterministic derivation (no instantiated IDs yet), caps, pairing, ablations, primary/secondary metrics, intention-to-treat contrasts, activation gates, uncertainty approach, stopping rule. No hidden tuning.
6. **Implementation and mechanical verification:** later, exact file inventory/diff, config digest, source commit, environment/dependency versions, exact commands, all test results (passed/failed/skipped), fixture expected/actual values, preservation of M3, proof of no unauthorized activity. Include failed attempts and fixes.
7. **Pilot evidence:** later, collection counts, runtime, seed/ID manifest, outcome counts by keeper × condition, observed phase durations, bait/reversal triggers and interruption reasons, motion-bound violations, activation checks, raw evidence paths and hashes. Report no-trigger episodes as well as successes.
8. **Fresh assessment:** later, paired outcome tables and uncertainty, induction/commitment measures, all predefined contrasts, outcome decomposition, nulls/negative results and caveats. Separate pilot from fresh results.
9. **Figures and interpretation:** one or two clearly labeled representative recorded traces (selection rule declared first), commitment/speed plots, compact paired condition comparisons. Never present a conceptual drawing as a learned or recorded trajectory. If no empirical data, label analytic illustrations explicitly.
10. **Review and decision log:** date, gate, owner authorization, exact frozen settings, deviations and rationale, outstanding tasks, proposed TODO updates (do not edit TODO), next requested authorization. Keep each intermediate checkpoint reviewable.

### Later evidence schema (if pilot/assessment authorized)

Propose an episode ledger containing condition, keeper, physical scenario ID, seed tags/sign/intent, split/stage, steps, outcome, reward, terminated/truncated, onset/trigger/reversal-completion step/time or explicit missing reason, keeper velocity at bait/trigger/release, ball/keeper position, minimum separation, release depth/time, actual target, physical-invariant counters. Record actual goal prevention and shot-conditioned metrics; no missing-value invention. For induction, use a matched landmark (e.g. 0.30 s after A1/A4 bait onset, aligned to same scenario's A0 clock), report early termination and availability rather than conditioning away inconvenient encounters. Retain sufficient step-level traces or compact per-episode diagnostic arrays to validate motion and state-machine timing, with hashes and reproducible trace selection. Predeclare exact per-step fields and storage cost; avoid gigantic commits. Write raw/large arrays and logs into ignored `artifacts/reactive-feint-v1/` fresh run directories, compact CSV/JSON/manifests/figures in `results/reactive_feint_v1/`. Use content hashes and include reproducible read-only verification code once authorized. Do not require rerunning the simulator to reconcile results. Data generated by this simulator are not human data.

## 9. Git workflow and hard restrictions

- Work on your own clean clone or worktree, with project-local pinned Python environment. Never modify the owner's checkout or assume their absolute path works on your computer. Confirm repo access and base SHA before editing. Do not overwrite an existing branch; coordinate if one already exists.
- Dedicated branch proposal `research-mohzak-reactive-feint-v1`, based on exact `615b96c9e4b75461eeb52b90728ebf2f0b1f9fe7`. Preserve `presentation-mohzak-calibration` and its original task separately; no mixing branches with M4. During Gate A only add the living report in its assigned directory. Do not merge into main, open an automatic merge workflow, or force push.
- Never edit PROJECT_SCOPE.md, TODO.md, AGENTS.md, README.md, CODEOWNERS, dependencies, original results, historical notebooks, frozen M3 config, shared official scenario banks or any M4 files. Future shared source changes require explicit approval and must be minimal opt-in changes on the isolated branch.
- No original training/development/held-out bank access, new PPO/SAC training, M3 checkpoint replay, offline fitting, reward shaping, self-play, diving, new physical dimensions, variable dribble speed, reactive shot timing or additional opponents beyond the approved ablations. No automatic retries, sweeps, threshold changes or outcome-driven benchmark redesign.
- No private data, raw tracking data, credentials, virtual environments, large checkpoints or course material in Git. Do not delete or overwrite any artifacts. Honor project dependency pins; no new dependencies without approval.
- At each gate, push compact allowed evidence, confirm exact remote SHA and send the owner the link to the living report, concise GO/NO-GO and any blockers. Coordinator reviews before the owner authorizes next gate. If approval is missing, stop. Actual code execution is performed in your own environment only after authorization.

## 10. First handoff message to return

Send the owner:

```
Calibration slides/attribution: <status and branch link>
Reactive Feint Gate A: <GO / CONDITIONAL GO / NO-GO>
Base commit: <exact SHA>
Remote branch / commit: <exact SHA and link>
Living report: <GitHub link>
Principal design decisions / deviations: <short summary>
Outstanding blockers: <none or list>
Next approval requested: <specific implementation/preflight cap, or deferral>
No simulator interactions or training performed: <confirm or disclose deviations>
```

We value a well-supported NO-GO as much as a successful pilot. This is an optional scientific investigation, not a requirement to produce a favorable RL result. The owner and coordinator will review each checkpoint independently.
