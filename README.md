# The Art of the Finish

**Deep reinforcement learning in 1v1 football.** University of Chicago graduate group project, FINM 33165 (Autumn 2026).

Can RL develop effective goalkeeping strategies? We independently reproduce the mathematical dynamics of IIT Kanpur's interception task as a reference, then build a lightweight top-down football encounter with dribbling, a separate ground shot, a finite goal and bounded two-dimensional goalkeeper movement. The learned goalkeeper is compared against meaningful heuristics using PPO and SAC, including unfamiliar opponents. BC and IQL on frozen simulation demonstrations are conditional on time.

## Start here

- [Project scope](PROJECT_SCOPE.md) — authoritative v3 contract, milestones and tests.
- [Project TODO](TODO.md) — shared milestone and parameter-calibration checklist.
- [Development instructions](AGENTS.md) — required for teammates and coding agents.
- [Research notes](docs/RESEARCH_NOTES.md) — detailed shared rationale, literature, alternatives, data sources and decisions.
- [Reference audit](docs/REPLICATION_AUDIT.md) — historical source analysis and exact terminal probes.

**Status:** Reference audit completed; enhanced simulator and learning runs not yet implemented or validated. First deliverable is a complete ground-shot encounter with reference fixtures, baseline visualization and a short PPO smoke run, documented in executed notebooks. No results reported yet. Additional features deferred until core works. Installation/run instructions will be added after testing.

## Repository workflow

Notebook-led, module-backed: sequential notebooks explain and demonstrate the research; reusable code lives in src/football_rl/, automated tests in tests/, actual configs in configs/, verified compact tables/plots in results/. Create directories and notebooks only as required. Local data, models, dependencies, course materials and scratch work stay ignored. Use branches and shared interfaces, keep private materials off GitHub. See scope for the notebook sequence and experiment freeze.

## Attribution

Inspired by [IIT Kanpur CS698R Penalty Shot Keeper](https://github.com/Exploration-Lab/CS698R-Project-Penalty-Shot-Keeper-6) by Akshat Sharma, Devanshu Singla, Naman Gupta and Sarthak Rout, supervised by Prof. Ashutosh Modi ([report](https://drive.google.com/file/d/1_xkMm-6JUh_VIgNew1a4vPjCpU2wdI5D/view), [presentation](https://docs.google.com/presentation/d/1IQWI3DyXmwVcbSVk2tw5AGpj2htmcwmImcwmi7AX3QY/edit)). The enhanced model is independently implemented and intentionally stylized, not a validated real-world football physics engine. Cite all external sources and distinguish historical results from our own. Contributor credits will be finalized with the group.
