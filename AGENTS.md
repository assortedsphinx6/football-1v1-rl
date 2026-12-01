# AGENTS.md — Shared development instructions

Read PROJECT_SCOPE.md completely before editing; it is the only binding implementation and experiment contract. Read docs/RESEARCH_NOTES.md for rationale and docs/REPLICATION_AUDIT.md for reference evidence. The audit predates scope v3; do not apply its old proposed experimental contract to the enhanced environment. Read existing code and notebooks before creating files. No independent reinterpretation or broad research/design rabbit holes.

## Current gate
M0/M1: independently reproduce reference fixtures, then build a minimal complete 2D ground-shot encounter with direct randomized attacker and continuous 2D keeper. Validate exact physics, baseline outcomes, notebook walkthrough and short PPO save/reload/eval. Do not begin full runs or optional mechanics before group review. Research notes contain ideas, not permission. No diving, extra defenders, vertical shots, self-play, full match, extra algorithms or scope expansion by default. Later M2 adds the agreed opponent families and SAC pilot. Prioritize working end-to-end over breadth.

## Organization and explanation
Use src/football_rl/ for shared importable code, tests/ for automated tests, notebooks/ for sequential, reproducible, richly explained research walkthroughs, configs/ only for actual configs, results/ for compact verified outputs. Do not create random top-level files, ad hoc scripts, duplicate notebooks, scattered notes, duplicate implementations or empty placeholders. Add modules only when needed. Keep scratch work in ignored artifacts/. Notebooks import shared functions; no independent simulator/algorithm copies, no hidden execution order, use fresh-kernel top-to-bottom runs and short default smoke mode. Markdown must explain mathematical assumptions, inputs/outputs, shapes, choices, tests and meaning of observed results. Include actual plots/results where small, no huge outputs or private content. Keep detailed context for teammates and agents now; human-facing cleanup after results freeze.

## Scientific and implementation boundaries
- GitHub single source of truth; task branches, scoped changes and review. Do not force-push main, overwrite teammates or alter shared contract without approval.
- Preserve reference mechanics in reference module; enhanced module intentionally differs as specified. Independent implementation and attribution; no copying unlicensed code or private course materials. Verify data terms before use.
- Use local Python environment and exact tested dependency pins, CPU, no global install or mandatory external service. Record exact commands and versions; no long runs until timed pilot/approval.
- Test physics and invariants, seeded replay, terminal event ordering and horizon, empty-goal/baseline sanity, Gymnasium/SB3 interface. A checker passing is not sufficient physics evidence.
- PPO/SAC use matched actual interactions, shared config, independent eval, fixed checkpoint rule. No held-out tuning, cherry-picking, invented results or silently discarded failures. No claim that a synthetic dataset is human data.
- BC/IQL share frozen data; no env steps during training; distinct terminal/truncation semantics. Cut optional work if deadline threatened.
- Log exact seeds, configs, steps, outcomes, runtime, checkpoint provenance and deviations. Preserve compact results/figures and actual experiment config. Keep large artifacts, logs, datasets, dependencies and private resources ignored.
- Handoff: list changed files, exact commands, actual tests/results, artifacts, assumptions/deviations, blockers and next gate. Distinguish planned, implemented, tested and validated. Stop at checkpoint for review. No unnecessary admin files.
