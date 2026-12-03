# The Art of the Finish

**Deep reinforcement learning in 1v1 football.** University of Chicago graduate group project, FINM 33165 (Autumn 2026).

Can RL develop effective goalkeeping strategies? We independently reproduce the mathematical dynamics of IIT Kanpur's interception task as a reference, then build a lightweight top-down football encounter with dribbling, a separate ground shot, a finite goal and bounded two-dimensional goalkeeper movement. The learned goalkeeper is compared against meaningful heuristics using PPO and SAC, including unfamiliar opponents. BC and IQL on frozen simulation demonstrations are conditional on time.

## Start here

- [Project scope](PROJECT_SCOPE.md) — authoritative v3.1 contract (v3.0 scientific scope unchanged), milestones and tests.
- [Project TODO](TODO.md) — shared milestone and parameter-calibration checklist.
- [Development instructions](AGENTS.md) — required for teammates and coding agents.
- [Research notes](docs/RESEARCH_NOTES.md) — detailed shared rationale, literature, alternatives, data sources and decisions.
- [Reference audit](docs/REPLICATION_AUDIT.md) — historical source analysis and exact terminal probes.

**Status (December 3):** M0/M1 accepted and integrated on December 1 ([PR #1](https://github.com/assortedsphinx6/football-1v1-rl/pull/1)). M2 development evidence reviewed through [Sandbox B `61d81bd`](https://github.com/assortedsphinx6/football-1v1-rl/commit/61d81bd2d1df50a67ec59097177f9e754e3cbd29) on `phase-m2-training-readiness`, not yet merged into main. Isolated PPO runtime diagnostics delivered and reviewed; owner approved B3 with unchanged lambda .95, existing sparse SAC, shared sparse reward/gamma .99, unchanged environment and heuristics, and closure of exploratory tuning. Physical parameter approval and official freeze remain separate. See TODO.md for archive verification and limitations. Mohzak's calibration and clean-rerun follow-up are reviewed, physical parameter approval and integration pending. Official experiments and held-out evaluation are not authorized. See TODO.md on main for current status and owner-approved gates.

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

Run the suite and reproduce both M1-era notebooks in fresh kernels. Executed copies stay under `artifacts/`. On the reviewed M2 branch the M1 notebook reads its historical pitch from the manifest and writes new checkpoint, timing and replay files into a unique `artifacts/m1-reproduction-*/` directory. On the older integrated M1 main, use a disposable checkout to avoid replacing historical local artifacts; execute notebook copies into artifacts, not in place.

```sh
python -m pytest -q
mkdir -p artifacts
jupyter nbconvert --to notebook --execute --output-dir=artifacts --ExecutePreprocessor.timeout=180 notebooks/00_reference.ipynb notebooks/01_football_end_to_end.ipynb
```

The [dependency pins](pyproject.toml), [experiment settings](configs/ppo_smoke.json) and [frozen pitch in the M1 manifest](results/m1_smoke.json) define the run. The [run manifest](results/m1_smoke.json) records tested versions, seeds, actual steps, timings, checkpoint hash and counts. The [episode CSV](results/m1_episodes.csv) supports paired comparisons. The checkpoint is local at `artifacts/m1_ppo.zip`. The [animated replay](results/m1_ppo_replay.gif) and [terminal trajectory](results/m1_ppo_encounter.png) show the first independent evaluation encounter.

## Reproduce M2 training readiness

The [executed M2 notebook at the reviewed branch commit](https://github.com/assortedsphinx6/football-1v1-rl/blob/18b870855580e843baacbf3b0bcae3225a37ed9e/notebooks/02_online_learning.ipynb) explains the opponents, keeper geometry, paired development results, learning curves and proposed budget. Both learners trained on an equal-probability direct/dribbling mixture. The two 20,480-transition pilots used the same 100 development encounters. The final in-distribution and adaptive banks are reserved for the coordinator-approved frozen experiment.

Run the following commands only in a separate checkout of the reviewed M2 branch (or after integration), not the current M1-only main or an active training checkout. From the project environment, run the default notebook to repeat both 4,096-transition smoke runs. The training command includes `--pilots` to opt into a new pair of timed pilots as well as the smoke runs.

```sh
mkdir -p artifacts
jupyter nbconvert --to notebook --execute --output-dir=artifacts --ExecutePreprocessor.timeout=180 notebooks/02_online_learning.ipynb
python -m football_rl.training --pilots
```

Each invocation writes to a fresh directory under `artifacts/m2-provisional-v1/`. The [readiness manifest](https://github.com/assortedsphinx6/football-1v1-rl/blob/18b870855580e843baacbf3b0bcae3225a37ed9e/results/m2_readiness.json) records settings, software and source hashes, local checkpoint filenames and SHA-256 digests, optimizer counters, separate clocks and paired development summaries. The [episode records](https://github.com/assortedsphinx6/football-1v1-rl/blob/18b870855580e843baacbf3b0bcae3225a37ed9e/results/m2_episodes.csv) identify every scenario, opponent and run, including the final partial training episode. The [experiment configuration](https://github.com/assortedsphinx6/football-1v1-rl/blob/18b870855580e843baacbf3b0bcae3225a37ed9e/configs/m2_readiness.json) pins the provisional pitch and both learners. Checkpoints are local and can be regenerated with the commands above.

## Calibration and independent diagnostics

Mohzak completed [empirical calibration](https://github.com/assortedsphinx6/football-1v1-rl/commit/89367a9bedb4168ff569aceae57e87646e943779): [executed notebook](https://github.com/assortedsphinx6/football-1v1-rl/blob/89367a9bedb4168ff569aceae57e87646e943779/notebooks/05_data_calibration.ipynb) and [aggregate manifest](https://github.com/assortedsphinx6/football-1v1-rl/blob/89367a9bedb4168ff569aceae57e87646e943779/results/m2_data_calibration.json), on `phase-m2-data-calibration` (not integrated). It examines 128 World Cup matches, 90 open-play footed one-on-one shots, two Metrica tracking matches and 2,600 development-only simulator encounters. Recommends retaining existing physics. The original research report's unavailable draft notebook is superseded. See TODO.md for limitations, verification, owner approval and integration gates. Do not interpret shot-time data as reset distributions or claim fitted capability bounds.

The [Sandbox A results](https://github.com/assortedsphinx6/football-1v1-rl/tree/18b870855580e843baacbf3b0bcae3225a37ed9e/results/m2_action_sandbox) are development evidence only. Additional PPO diagnostics require isolation and explicit approval; neither the terminal-distance reward nor potential shaping is adopted for official training. The final configuration, official training, generalization and conditional BC/IQL remain separate gates.

## Repository workflow

Notebook-led, module-backed: sequential notebooks explain and demonstrate the research; reusable code lives in src/football_rl/, automated tests in tests/, actual configs in configs/, verified compact tables/plots in results/. Create directories and notebooks only as required. Local data, models, dependencies, course materials and scratch work stay ignored. Use branches and shared interfaces, keep private materials off GitHub. See scope for the notebook sequence and experiment freeze.
