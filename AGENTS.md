# AGENTS.md — Shared development instructions

## Authority and scope

Read [PROJECT_SCOPE.md](PROJECT_SCOPE.md) in full before editing. It is the governing group research specification. Also read the current README, any replication audit, shared interface and experiment configs before starting. If a conflict or material ambiguity exists, report it to the group rather than silently changing the scope. These instructions apply to every coding agent and teammate.

The project is a stylized 1v1 football finishing replication and focused extension of the IIT Kanpur CS698R Penalty Shot Keeper project. Preserve the original mathematical dynamics; use football terminology in new documentation and plots. Do not introduce realistic physics, shooting mechanics, extra algorithms, external datasets, self-play or other scope expansion without group approval.

## First milestone: environment audit and validation

Until the group accepts Workstream A, do not start full training or parallel algorithm implementation. Audit the reference repository, available report/presentation and relevant course materials. Establish one minimally compatible, headless, shared simulator and goalkeeper wrapper; implement and test shared heuristic attackers and keeper baselines. Document reference-vs-implementation discrepancies and actual commands/results in REPLICATION_AUDIT.md and README.md. Follow section 9.4 of PROJECT_SCOPE.md. Run only bounded smoke tests/pilots at this stage.

Check source reuse permissions; if no permission is established, independently implement the documented dynamics and credit the reference. Do not copy or commit the original repository, private course materials, saved reference policies or private lecture notes. If a source is unavailable, state that clearly.

## Development boundaries

- GitHub is the source of truth. Use a dedicated task branch, keep changes scoped, avoid simultaneous modifications of shared interfaces, and coordinate integration with the group. Never force-push main or overwrite unrelated work.
- After Workstream A approval, use the shared environment and evaluator for online RL (B), offline RL (C) and evaluation (D). No duplicate environment implementations or incompatible reward definitions.
- Use a minimal supported Python setup with pinned dependencies and CPU support. Do not require external logging services or special hardware. Use the existing interface and library conventions; document necessary compatibility changes.
- Keep environment dynamics, termination ordering, observation encoding, action bounds and reward semantics faithful to the reference unless the group explicitly approves a documented correction. Test before and after any accepted change.
- Read the scope for exact experiment defaults; do not treat proposed budgets as finalized until pilot and group review. Run short smoke tests before expensive jobs. Do not initiate large runs or broad tuning without coordination.
- Train PPO and SAC against the same fixed attacker with matched environment interaction budgets and common reward settings. Preserve held-out opponent separation; no test-driven checkpoint selection or evaluation leakage.
- BC and IQL use identical frozen demonstrations and no fresh simulator interactions during training. Use reward-aware IQL as specified, not ordinary SAC on a static buffer. Offline RL remains removable at the agreed scope gate.
- Log actual seeds, configurations, dependency versions, transitions, outcomes, timings and checkpoint provenance. Never fabricate, cherry-pick or silently discard results; report failed runs and truncations. Generate figures from recorded outcomes.
- Keep reproducible source, configs, tests and compact results/ figures in Git. Keep bulky checkpoints, datasets, raw logs, local environments, credentials and private reference material outside Git. Avoid committing generated binary artifacts without approval.

## Acceptance and handoff

For each task, report changed files, exact commands, tests executed and observed outcomes, artifacts produced, deviations, remaining blockers and next dependency. Distinguish proposed, implemented, tested and validated work. Do not claim successful execution without evidence.

Before merging, run relevant tests and check that your changes respect the shared contract. Use pull requests for teammate integration once development begins. Keep this workflow lightweight; the scope document defines the required scientific outputs and stopping rules.
