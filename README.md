# The Art of the Finish

**Deep reinforcement learning in 1v1 football.** University of Chicago graduate group project, FINM 33165 (Autumn 2026).

Can RL develop effective goalkeeping strategies? We independently reproduce the mathematical dynamics of IIT Kanpur's interception task as a reference, then build a lightweight top-down football encounter with dribbling, a separate ground shot, a finite goal and bounded two-dimensional goalkeeper movement. The learned goalkeeper is compared against meaningful heuristics using PPO and SAC, including unfamiliar opponents. BC and IQL on frozen simulation demonstrations are conditional on time.

## Start here

- [Project scope](PROJECT_SCOPE.md) — authoritative v3 contract, milestones and tests.
- [Project TODO](TODO.md) — shared milestone and parameter-calibration checklist.
- [Development instructions](AGENTS.md) — required for teammates and coding agents.
- [Research notes](docs/RESEARCH_NOTES.md) — detailed shared rationale, literature, alternatives, data sources and decisions.
- [Reference audit](docs/REPLICATION_AUDIT.md) — historical source analysis and exact terminal probes.

## Run the M0/M1 prototype

The executed [reference walkthrough](notebooks/00_reference.ipynb) verifies the step-88/90 fixtures. The [end-to-end notebook](notebooks/01_football_end_to_end.ipynb) walks through one transition, runs the physics tests, compares goalkeepers on common scenarios and replays the final CPU PPO smoke checkpoint. Open either notebook to see the saved outputs.

From the repository root on macOS or Linux, create the project environment and register its local Jupyter kernel. The tested system used Python 3.11.4 on an Apple M1 with macOS 26.3.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[demo]'
python -m pip check
python -m ipykernel install --sys-prefix --name football-m1 --display-name "Football M1 (Python 3.11)"
```

Run the test suite and regenerate both notebooks, including a new 4,096-transition training run. Each notebook starts a fresh kernel. Re-execution writes new local checkpoint, timing and replay files.

```sh
python -m pytest -q
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=180 notebooks/00_reference.ipynb notebooks/01_football_end_to_end.ipynb
```

The [dependency pins](pyproject.toml), [experiment settings](configs/ppo_smoke.json) and [pitch defaults](src/football_rl/config.py) define the run. The [run manifest](results/m1_smoke.json) records tested versions, seeds, actual steps, timings, checkpoint hash and counts. The [episode CSV](results/m1_episodes.csv) supports paired comparisons. The checkpoint is local at `artifacts/m1_ppo.zip`. The [animated replay](results/m1_ppo_replay.gif) and [terminal trajectory](results/m1_ppo_encounter.png) show the first independent evaluation encounter.

## Repository workflow

Notebook-led, module-backed: sequential notebooks explain and demonstrate the research; reusable code lives in src/football_rl/, automated tests in tests/, actual configs in configs/, verified compact tables/plots in results/. Create directories and notebooks only as required. Local data, models, dependencies, course materials and scratch work stay ignored. Use branches and shared interfaces, keep private materials off GitHub. See scope for the notebook sequence and experiment freeze.

## Attribution

Inspired by [IIT Kanpur CS698R Penalty Shot Keeper](https://github.com/Exploration-Lab/CS698R-Project-Penalty-Shot-Keeper-6) by Akshat Sharma, Devanshu Singla, Naman Gupta and Sarthak Rout, supervised by Prof. Ashutosh Modi ([report](https://drive.google.com/file/d/1_xkMm-6JUh_VIgNew1a4vPjCpU2wdI5D/view), [presentation](https://docs.google.com/presentation/d/1IQWI3DyXmwVcbSVk2tw5AGpj2htmcwmImcwmi7AX3QY/edit)). The enhanced model is independently implemented and intentionally stylized, not a validated real-world football physics engine. Cite all external sources and distinguish historical results from our own. Contributor credits will be finalized with the group.
