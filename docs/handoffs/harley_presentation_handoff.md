# Harley — Presentation visuals and reference evidence

**Project:** The Art of the Finish: 1v1 Football DRL | FINM 33165, University of Chicago  
**Assigned work:** Editable presentation assets and reference comparison (not final research conclusions)  
**Target:** Return a first usable package by December 4. Presentation December 7, 2026, 3 PM Chicago time, 10 minutes + 5 minutes Q&A. Every teammate participates.

## 1. Instructions for the AI agent

Use this document as a self-contained task brief. Produce actual editable source assets and a short handoff, not just a plan. Ground every figure and statement in the current repository or cited source. If access is missing, report it and deliver what can be supported. Do not invent performance figures, claim RL wins, or portray stylized physics as real football.

Repository: https://github.com/assortedsphinx6/football-1v1-rl

Reviewed integrated main checkpoint: `a9b3bf94dad40ea7fea345ebc8e663fa54670b0c`.

Read the latest `PROJECT_SCOPE.md`, `AGENTS.md`, `TODO.md`, `README.md`, `docs/RESEARCH_NOTES.md` and `docs/REPLICATION_AUDIT.md` from main. Work from the pinned reviewed checkpoint for assets; GitHub supersedes older scope documents. M0–M2 are integrated; final configuration freeze, official training and generalization are separate Coordinator 02 responsibilities. Do not start those experiments.

Original reference: [IIT Kanpur CS698R Penalty Shot Keeper](https://github.com/Exploration-Lab/CS698R-Project-Penalty-Shot-Keeper-6/tree/c70199b72f7ac15f4c0ec2b45b736d41036eb08e). Use the original report/slides if supplied privately, and the audited reference notes. Do not redistribute private course materials or copy unlicensed reference code into the repository.

## 2. Branch and isolation

```sh
git clone https://github.com/assortedsphinx6/football-1v1-rl.git football-visuals-harley
cd football-visuals-harley
git fetch origin
git switch -c presentation-harley-assets a9b3bf94dad40ea7fea345ebc8e663fa54670b0c
git status --short
git rev-parse HEAD
```

Use a separate clone or worktree. If branch already exists, inspect and coordinate instead of overwriting. Do not edit shared simulator, evaluation code, configuration, tests, notebooks, dependency pins, governance or historical evidence. No pushes to main, merge, force push, training, or final/held-out performance rollouts. Read actual source for illustrations; do not build an alternative simulator. Only add the requested compact review assets inside `results/presentation/harley/`. Use ignored `artifacts/` for scratch files.

## 3. Research context and visual specifications

The question: can online deep reinforcement learning discover useful goalkeeping strategies from sparse outcome rewards, how do PPO and SAC differ, and how do policies generalize to an unfamiliar attacker? The project independently reproduces core reference mechanics, then studies a separate stylized two-dimensional finishing environment. It is not a conventional penalty shootout or full football simulation.

### A. Reference versus enhanced comparison

Make an editable table with columns Reference IIT Kanpur / Our enhanced environment / Why it matters. Use the actual reference audit and scope. Include normalized reference coordinates, scalar lateral action, fixed keeper x, original acceleration/streak mechanic, continuing attacker trajectory control and goal-first terminal ordering, compared with SI units, bounded 2D goalkeeper velocity control, separate ground shot, finite goal and swept earliest-event collision (goal wins exact goal/contact tie). Reference network input was 47 dimensions; the independent mathematical implementation retains equivalent information in six scalars. Our observation has 14 fields. Do not describe the reference as realistic penalty physics, or compare its reported results directly to ours as if tasks were identical. Historical SAC score is not verified. Separate reference authors' claims from our own reproduced fixtures. Cite the pinned reference and audit next to the table.

### B. Pitch and encounter diagram

Use a clean vector schematic with consistent coordinates and units. Pitch `[0,25] × [-12,12]` metres, goal plane x=25, goal opening strict y∈(-3.66,3.66) (7.32 m). Attacker moves toward +x. Attacker starts x=25−U(14,20), y∈[-5,5]. Keeper starts (23.5,0) at rest; movement bounds x∈[13,24.5], y∈[-12,12]. Dribble 3–6 m/s; keeper max speed 4.5 m/s, acceleration 8 m/s²; combined effective reach 0.7 m. Show the 8–12 m **longitudinal depth** release region (x∈[13,17]), not a radial arc. Ball follows attacker until release, then independent straight ground flight at 15–25 m/s; attacker stops. Show target y within ±3.4 m, dt 0.05 s, forced shot at 5 s and horizon 8 s. Label values as owner-approved modeling settings, not all empirical athlete measurements. Use readable labels, restrained colors, consistent attacker/keeper/ball legend. Clearly mark illustrative paths as schematics rather than recorded trajectories.

### C. State/action/reward diagram

The keeper receives 14 normalized float32 observation fields in order: attacker (x,y,vx,vy), keeper (x,y,vx,vy), ball (x,y,vx,vy), phase, elapsed time. Opponent latent parameters and future shot aim are not exposed; partial observability is intentional. Two-dimensional Box action `a ∈ [-1,1]^2` specifies desired velocity: `v_target = 4.5 a / max(1, ||a||_2)`. Velocity change is capped at `8 dt`; positions remain within movement bounds. Show the loop observation → policy → bounded actuator → environment → next observation / reward. Sparse reward 0 ongoing, −1 goal, +1 save/interception/miss, technical truncation 0 reported separately. Do not call every non-goal a shot save.

### D. Opponent illustration

Read `src/football_rl/opponents.py` and `env.py` for the actual policy. Direct attacker runs straight toward goal; dribbler uses bounded heading `theta(t)=A sin(2πft+phi)` with A∈[.35,.75] radians, f∈[.45,.85] Hz, seeded phase, positive forward velocity and lateral boundary cap. Both are training families. Adaptive opponent is held out: at shot time it evaluates five legal goal-plane aims and maximizes distance from the current keeper to the finite shot segment, with seeded tie-breaking. It uses present positions, not future keeper actions; it is adaptive shot **placement**, not a new reactive timing or dodging policy. Verify exact approach behavior from source. Use conceptual diagrams only for adaptive behavior; do not execute reserved scenarios or report held-out results.

### E. Evidence and replay assets

Use already recorded notebooks, `results/m1_ppo_replay.gif`, `results/m1_ppo_encounter.png`, and archived M2 manifests/ledgers. Provide a compact curated inventory of a goal, save and pre-shot interception if existing recorded trajectories are available. If only outcome rows exist, make explicitly labeled schematic illustrations rather than invent a recorded replay. No new performance rollouts needed. Identify source path, commit, bank, policy and scenario ID where applicable. Existing M1 replay is historical, not the official learned policy.

Verified development numbers on common 100-scenario development bank (not final results): stationary 35%, random 29%, greedy 81%, rush 75%, angle-aware 56%; original PPO 1%/4%, sparse SAC 70%/74%, selected B3 PPO 39%/45% at seeds 17/23 and 102,400 training interactions each. If making an optional development-results chart, label it clearly as development, with per-seed values and mean, and include all five baselines. B1/B3 tied at mean 42%; B3 selected by stronger worst seed and mean curve area. Do not claim superiority, final sample efficiency, or generalization. Small supervised greedy-fit actor probe is diagnostic only (not formal BC). Mohzak owns calibration slide materials; don't duplicate those.

## 4. Reference attribution

Create `references.md` with each source's title, authors or organization, year, link/DOI, exact use and verification status. At minimum cover original IITK project and report, PPO (Schulman et al., 2017), SAC (Haarnoja et al., 2018), IQL (Kostrikov et al., 2021/2022), course BC method as supplied, Gymnasium/SB3, and StatsBomb/Metrica if cited. Verify exact publication metadata and primary links rather than inventing citations. BC is a method, not a single arbitrary paper; use an appropriate course or primary reference and explain. Cite data providers and coordinate any required logo/terms with Mohzak. Do not include private lecture slides/captions or external copyrighted figures in Git; redraw independent conceptual diagrams with attribution. Record unresolved source checks.

## 5. Deliverable

Create a coherent editable package under `results/presentation/harley/`:

- `intro_slides.pptx` (3–4 editable slides, 16:9): motivation/reference, environment, observation/action/reward and experimental design/opponent split. Use native editable shapes/text or provide editable source equivalents for diagrams. Aim for roughly 2–3 minutes total, not the entire ten-minute presentation. If PowerPoint creation is unavailable, deliver `slide_outline.md` with complete slide copy and layout plus editable SVGs; state the limitation.
- `reference_comparison.md` (or CSV) with traceable sources.
- `pitch.svg`, `policy_interface.svg`, `opponents.svg` (editable vector source; PNG previews optional). Actual assets, not empty placeholders.
- `replay_inventory.md` with existing evidence links and any illustrative/recorded distinction.
- `references.md` and `handoff.md` with asset index, source commit/file references, assumptions, suggested slide notes, known limitations and checks completed.

Use visual clarity: large readable type, minimal prose, SI units, legible legends, consistent colors, accessible contrast, no decorative overload. Open/render the deliverables and inspect for clipping, overlap, wrong axes or labels. Keep compact; no raw data, local model files, private materials, oversized video or duplicate research notebooks. Do not claim final presentation is complete; Coordinator 02 will assemble final results and narrative.

## 6. Review and push

```sh
git add results/presentation/harley/
git diff --cached --stat
git diff --cached --name-only
git commit -m 'Prepare editable reference and environment presentation assets'
git push -u origin presentation-harley-assets
git rev-parse HEAD
```

Verify remote SHA using `git ls-remote origin refs/heads/presentation-harley-assets`. Send coordinator branch link, commit SHA, asset list, what you actually verified and any blockers. Stop for review. Do not merge or modify canonical project files.

## 7. Scope boundary

This is supporting work only. Coordinator 02 owns experimental freeze, official PPO/SAC training, held-out evaluation, BC/IQL feasibility and final conclusions. No new environmental complexity, algorithms, tuning, evaluation protocol decisions, or fabricated results. If a requested visual cannot be supported by available evidence, label it illustrative or omit it with an explanation. The final project may find greedy strongest; do not design slides to conceal that possibility.

## Coordination with M3 preparation (December 3)

Coordinator 02 is preparing the official experiment protocol. Do not implement it, run it, or treat its proposed settings as frozen. Use the reviewed M2 code/data at the pinned base and distinguish historical development results from final evidence. The handoff may now be hosted on a newer docs-only main commit; the original integrated a9b3bf9 base remains intentionally pinned. Mohzak handles calibration visuals and data-use verification; coordinate attribution without duplicating his work. Send branch SHA and editable assets for Coordinator 02 review.
