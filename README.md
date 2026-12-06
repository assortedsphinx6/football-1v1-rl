# The Art of the Finish

**Deep reinforcement learning in 1v1 football.** University of Chicago graduate group project, FINM 33165 (Autumn 2026).

Can RL develop effective goalkeeping strategies? We independently reproduce the mathematical dynamics of IIT Kanpur's interception task as a reference, then build a lightweight top-down football encounter with dribbling, a separate ground shot, a finite goal and bounded two-dimensional goalkeeper movement. The learned goalkeeper is compared against meaningful heuristics using PPO and SAC, including unfamiliar opponents. BC and IQL learn from one frozen dataset of simulated demonstrations.

## Scientific baseline · December 4

M0–M4 are accepted and integrated. All original training, demonstration collection and evaluation authorizations have been consumed. Six online policies used 1,228,800 training interactions. Six offline policies used 300 frozen demonstration episodes (11,433 transitions) and 60,000 Adam steps. The 12 trained policies and historical heuristic comparisons account for 25,500 official final evaluation encounters with zero truncations across M3 and M4.

| Method | Mean IID prevention | Mean adaptive prevention |
|---|---:|---:|
| PPO | 34.17% | 0% |
| SAC | 53.37% | 10.40% |
| BC | 58.33% | 12.07% |
| IQL | 55.67% | 11.93% |

Rush and greedy remain the strongest comparators. The paired IID difference for IQL minus BC was −2.67 percentage points (sample SD 6.53 pp across seeds). The matched-scenario 95% interval was [−4.24, −1.10] pp conditional on the fixed policies. Three seeds and one offline dataset limit generalization. Different data access and optimization budgets preclude a causal online-versus-offline comparison. [M3 results](results/m3_final/) · [M4 results](results/m4_final/)

All six official notebooks are available: [00 reference](notebooks/00_reference.ipynb), [01 environment](notebooks/01_football_end_to_end.ipynb), [02 online learning](notebooks/02_online_learning.ipynb), [03 evaluation](notebooks/03_evaluation.ipynb), [04 offline learning](notebooks/04_offline_learning.ipynb) and [05 calibration](notebooks/05_data_calibration.ipynb).

Accepted checkpoints: [M3 615b96c](https://github.com/assortedsphinx6/football-1v1-rl/commit/615b96c9e4b75461eeb52b90728ebf2f0b1f9fe7) · [B e679ec1](https://github.com/assortedsphinx6/football-1v1-rl/commit/e679ec1d79f3d91527a050d6404062e0b5e4b212) · [C1 5d0e5f7](https://github.com/assortedsphinx6/football-1v1-rl/commit/5d0e5f786612f6cb0415519f08b353c343c64400) · [C2 16b66bc](https://github.com/assortedsphinx6/football-1v1-rl/commit/16b66bc8a970a22149a8255056f88816de7e8337) · [D1 e5032a1](https://github.com/assortedsphinx6/football-1v1-rl/commit/e5032a1f72f009c872b81c7a9899f1456fc6105e) · [D2 2752761](https://github.com/assortedsphinx6/football-1v1-rl/commit/27527610ce9f31cf62d5ba95ccd2f526e74a1114). [Preflight](results/m4_preflight/) · [Dataset](results/m4_dataset/) · [Fits](results/m4_fits/) · [Notebook receipt](results/m4_notebook/verification.json)

Konark completed the independent Windows reproduction. Gate A and the B1/B2 endpoint diagnostics have since been accepted. The December 6 checklist records the current status across branches. [Windows report](docs/qa/konark_reproduction.md) · [Portability handoff](docs/qa/portability.md) · [Master checklist](https://github.com/assortedsphinx6/football-1v1-rl/blob/ffa9888e371656729f96091089d5ba4acf1524e4/TODO.md) · [Research register H1–H15 and A01–A34](https://github.com/assortedsphinx6/football-1v1-rl/blob/df31ccc4d6bff0669652bf01dd9db9497edebdf6/docs/handoffs/m3_failure_mode_investigation.md)

## Start here

- [Project scope](PROJECT_SCOPE.md) — authoritative v3.1 contract (v3.0 scientific scope unchanged), milestones and tests.
- [December 6 master checklist](https://github.com/assortedsphinx6/football-1v1-rl/blob/ffa9888e371656729f96091089d5ba4acf1524e4/TODO.md) — current coordination. [Integrated historical checklist](TODO.md).
- [Development instructions](AGENTS.md) — required for teammates and coding agents.
- [Research notes](docs/RESEARCH_NOTES.md) — detailed shared rationale, literature, alternatives, data sources and decisions.
- [Reference audit](docs/REPLICATION_AUDIT.md) — historical source analysis and exact terminal probes.

## Official M3 results

M3 was accepted and integrated on December 4. The single authorized final IID and held-out adaptive evaluation is complete and its authorization is consumed.

Both official notebooks reproduce their tables and figures from committed evidence without simulation, training or private checkpoints.

- [02 · Online learning](notebooks/02_online_learning.ipynb) follows all six PPO and SAC runs through their fixed endpoints. [Official training evidence](results/m3_official/)
- [03 · Independent evaluation](notebooks/03_evaluation.ipynb) compares the six checkpoints and five heuristics on the final banks. [Final evaluation evidence](results/m3_final/)
- [Rendered figure gallery and notebook checks](notebooks/review/README.md)

## Historical M0/M1 prototype reproduction

The commands in this and the M2 section document earlier experiments. Current M3 review uses the saved evidence linked above. Any new training or simulator run requires separate authorization.

The executed [reference walkthrough](notebooks/00_reference.ipynb) verifies the step-88/90 fixtures. The [end-to-end notebook](notebooks/01_football_end_to_end.ipynb) walks through one transition, runs the physics tests, compares goalkeepers on common scenarios and replays the final CPU PPO smoke checkpoint. Open either notebook to see the saved outputs.

## Reproduction environment

Use Python 3.11 from the repository root. The runtime provenance check includes setuptools. Install 80.9.0 explicitly in the virtual environment as well as the pinned demo dependencies. Git attributes protect checkout bytes on all platforms, including the two accepted CRLF CSVs. For an existing Windows checkout with local edits, use a fresh clone or worktree of this branch to pick up the attributes.

**macOS or Linux**

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install setuptools==80.9.0 -e '.[demo]'
python -m pip check
python -m ipykernel install --sys-prefix --name football-m1 --display-name "Football M1 (Python 3.11)"
mkdir -p artifacts/qa/notebooks
python -m nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=football-m1 --ExecutePreprocessor.timeout=180 --output-dir=artifacts/qa/notebooks notebooks/00_reference.ipynb
```

**Windows PowerShell** (works without activation)

```powershell
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"
& $py -m pip install setuptools==80.9.0 -e '.[demo]'
& $py -m pip check
& $py -m ipykernel install --sys-prefix --name football-m1 --display-name "Football M1 (Python 3.11)"
New-Item -ItemType Directory -Force artifacts/qa/notebooks | Out-Null
& $py -m nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=football-m1 --ExecutePreprocessor.timeout=180 --output-dir=artifacts/qa/notebooks notebooks/00_reference.ipynb
```

Use the same kernel override for all seven notebooks. It takes precedence over the historical kernelspec stored in each accepted notebook. For GUI use, select the registered Football M1 kernel. PowerShell users who activate `.\.venv\Scripts\Activate.ps1` can use `python -m` for the remaining commands.

Notebook 01 displays the test count, pitch representation and checkpoint information from its historical kernel. A new execution runs the current suite and writes its 4,096-step smoke checkpoint under a unique `artifacts/m1-reproduction-*/`. Notebook 05 needs about 525 MB of public data and network access on first use. Its fresh output and exact comparison live under `artifacts/calibration/`. Use a 600-second cell timeout for calibration.

From the project environment, these checks read saved evidence and run static inference. The strict M4 fit verifier is available separately for original-platform byte replay. [Commands, evidence levels and limitations](docs/qa/portability.md)

```sh
python -m pytest -q
python -m pytest -q results/m4_final/test_static.py
python -m football_rl.qa.m4
python -m football_rl.qa.m4_inventory
python results/m3_official/verify.py --numerical
python results/m3_final/verify.py --numerical
```

The [dependency pins](pyproject.toml), [experiment settings](configs/ppo_smoke.json) and [frozen pitch in the M1 manifest](results/m1_smoke.json) define the run. The [run manifest](results/m1_smoke.json) records tested versions, seeds, actual steps, timings, checkpoint hash and counts. The [episode CSV](results/m1_episodes.csv) supports paired comparisons. The checkpoint is local at `artifacts/m1_ppo.zip`. The [animated replay](results/m1_ppo_replay.gif) and [terminal trajectory](results/m1_ppo_encounter.png) show the first independent evaluation encounter.

## Historical M2 training-readiness reproduction

The [archived M2 readiness walkthrough](notebooks/02_m2_readiness_archive.ipynb) preserves the executed development notebook and its outputs. Both learners trained on an equal-probability direct/dribbling mixture. The two 20,480-transition pilots used the same 100 development encounters.

The historical workflow below used a separate checkout. Executing the archived notebook starts two 4,096-transition smokes. The training command also starts timed pilots.

```sh
mkdir -p artifacts
python -m nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=football-m1 --output-dir=artifacts --ExecutePreprocessor.timeout=180 notebooks/02_m2_readiness_archive.ipynb
python -m football_rl.training --pilots
```

Each invocation writes to a fresh directory under `artifacts/m2-provisional-v1/`. The [readiness manifest](https://github.com/assortedsphinx6/football-1v1-rl/blob/18b870855580e843baacbf3b0bcae3225a37ed9e/results/m2_readiness.json) records settings, software and source hashes, local checkpoint filenames and SHA-256 digests, optimizer counters, separate clocks and paired development summaries. The [episode records](https://github.com/assortedsphinx6/football-1v1-rl/blob/18b870855580e843baacbf3b0bcae3225a37ed9e/results/m2_episodes.csv) identify every scenario, opponent and run, including the final partial training episode. The [experiment configuration](https://github.com/assortedsphinx6/football-1v1-rl/blob/18b870855580e843baacbf3b0bcae3225a37ed9e/configs/m2_readiness.json) pins the provisional pitch and both learners. Historical checkpoints are stored locally.

## Calibration and independent diagnostics

Mohzak completed [empirical calibration](https://github.com/assortedsphinx6/football-1v1-rl/commit/89367a9bedb4168ff569aceae57e87646e943779): [executed notebook](https://github.com/assortedsphinx6/football-1v1-rl/blob/89367a9bedb4168ff569aceae57e87646e943779/notebooks/05_data_calibration.ipynb) and [aggregate manifest](https://github.com/assortedsphinx6/football-1v1-rl/blob/89367a9bedb4168ff569aceae57e87646e943779/results/m2_data_calibration.json), originally on `phase-m2-data-calibration`, now integrated. It examines 128 World Cup matches, 90 open-play footed one-on-one shots, two Metrica tracking matches and 2,600 development-only simulator encounters. Owner approved retaining existing physics. The original research report's unavailable draft notebook is superseded. See TODO.md for limitations, verification and the current decision gate. Do not interpret shot-time data as reset distributions or claim fitted capability bounds.

The [Sandbox A results](https://github.com/assortedsphinx6/football-1v1-rl/tree/18b870855580e843baacbf3b0bcae3225a37ed9e/results/m2_action_sandbox) are development evidence only. Additional PPO diagnostics require isolation and explicit approval; neither the terminal-distance reward nor potential shaping is adopted for official training. The frozen M3 configuration, official training evidence and final evaluation are integrated.

## Repository workflow

Notebook-led, module-backed: sequential notebooks explain and demonstrate the research; reusable code lives in src/football_rl/, automated tests in tests/, actual configs in configs/, verified compact tables/plots in results/. Create directories and notebooks only as required. Local data, models, dependencies, course materials and scratch work stay ignored. Use branches and shared interfaces, keep private materials off GitHub. See scope for the notebook sequence and experiment freeze.
