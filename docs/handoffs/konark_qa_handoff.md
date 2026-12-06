# Konark — Independent reproduction and QA

> **Historical assignment, superseded December 6.** The M2 pin and authorization statements below describe the original assignment. Official M3/M4 work is complete and the original authorizations have been consumed. See the [completed Windows report](../qa/konark_reproduction.md), [portability corrections](../qa/portability.md) and [current master checklist](https://github.com/assortedsphinx6/football-1v1-rl/blob/ffa9888e371656729f96091089d5ba4acf1524e4/TODO.md).

**Project:** The Art of the Finish: 1v1 Football DRL | FINM 33165, University of Chicago  
**Assigned work:** Independent verification of the integrated development repository  
**Target:** Return evidence by December 4, preferably early enough for the official experiment preflight. Presentation: December 7, 2026, 3 PM Chicago time (10 minutes + 5 minutes Q&A).

## 1. Instructions for the AI agent

Treat this document as the task brief, not permission to expand the research. Work with Konark's local checkout and execute the checks; do not merely describe commands. Read the authoritative repository files before beginning. If GitHub access, dependencies, or artifacts are unavailable, report the specific blocker and complete the remaining checks. Do not fabricate results or silently skip failures.

Repository: https://github.com/assortedsphinx6/football-1v1-rl

Reviewed integrated main checkpoint: `a9b3bf94dad40ea7fea345ebc8e663fa54670b0c`.

Read `PROJECT_SCOPE.md`, `AGENTS.md`, `TODO.md`, `README.md`, `docs/RESEARCH_NOTES.md`, and `docs/REPLICATION_AUDIT.md` from main. GitHub supersedes older shared documents. The owner has accepted M0–M2, including calibration and PPO diagnostics. Official training and reserved evaluation remain unauthorized at this checkpoint. The coordinator, not this agent, owns the official freeze.

## 2. Branch and isolation

Use a new local clone or separate worktree; never switch someone else's active checkout. For a new clone:

```sh
git clone https://github.com/assortedsphinx6/football-1v1-rl.git football-qa-konark
cd football-qa-konark
git fetch origin
git switch -c qa-konark-reproduction a9b3bf94dad40ea7fea345ebc8e663fa54670b0c
git status --short
git rev-parse HEAD
```

If this branch already exists, inspect its state and coordinate rather than overwrite it. Record the actual base SHA. Read newer main governance if it has advanced, without merging later scientific changes into this fixed reproduction. Do not commit credentials, dependencies, datasets, local models, full logs, or private course materials. Do not modify existing files, source code, tests, configs, dependency pins, notebooks, README, TODO, scope, AGENTS or CODEOWNERS. Report issues instead of fixing them. No force push, merge, or push to main.

## 3. Required checks in order

### A. Reproduce installation

Use Python 3.11 and CPU. For macOS/Linux, from the checkout:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[demo]'
python -m pip check
python -m ipykernel install --sys-prefix --name football-m1 --display-name 'Football M1 (Python 3.11)'
mkdir -p artifacts/qa-konark
```

Use equivalent commands on Windows if necessary. Exact expected versions come from `pyproject.toml`: NumPy 2.2.6, Gymnasium 1.2.2, Torch 2.9.1, SB3 2.7.1, matplotlib 3.10.7; demo extras pytest 8.4.2, ipykernel 7.1.0, nbconvert 7.16.6, pandas 2.3.3, pillow 12.0.0. Record OS/architecture, CPU, memory, Python and actual package versions. Do not change pins or install globally to make a failure disappear.

### B. Regression suite

```sh
python -m pytest -q
```

The reviewed training branch reported 109 passed and one Gymnasium wrapper advisory. This is a comparison point, not a result to assume. Record actual test count, failures, warnings, exit code and elapsed time; save local logs. Inspect failures sufficiently to provide file/test name and reproducible error, but do not alter tests. The existing suite contains reserved-bank membership/rejection checks and artificial adaptive-opponent fixtures: these structural tests are permitted; do not run learned-policy or heuristic performance evaluation on reserved M3 scenarios.

### C. Fresh-kernel notebook checks

Inspect notebook code first to confirm bounded default behavior, then execute **copies** into `artifacts/qa-konark`, not tracked notebooks:

```sh
jupyter nbconvert --to notebook --execute --output-dir=artifacts/qa-konark --ExecutePreprocessor.timeout=180 notebooks/00_reference.ipynb notebooks/01_football_end_to_end.ipynb
jupyter nbconvert --to notebook --execute --output-dir=artifacts/qa-konark --ExecutePreprocessor.timeout=180 notebooks/02_online_learning.ipynb
```

The historical M1 evaluation IDs are separate from reserved M3 banks; reproducing the existing M1 notebook is permitted. For 02, keep `RERUN_PILOTS = False`; the default performs two 4,096-transition smoke runs and reads archived development results. Do not set any longer-run flags, use `--pilots`, retrain Sandbox A/B, or regenerate missing long-run checkpoints. If a later notebook cell needs ignored local binaries absent from a fresh clone, report the exact cell and artifact, retain the executed prefix/trace, and verify the archive-only sections separately if possible using a scratch copy. No changes to canonical notebooks. Record each notebook's execution status, elapsed time, cell count, errors, and output location. Keep notebook copies local.

### D. Compare actual reproducibility evidence

- Reference fixture expectations: straight centered save at step 88, fixed lateral attacker versus stationary keeper goal at step 90, original goal-first ordering. Check the actual reference notebook and tests, not an invented result.
- M1 archived outcomes: greedy development 36 saves + 12 interceptions out of 64; these are NOT the PPO counts. Historical M1 PPO evaluation had 34 saves out of 128. Compare deterministic historical fixtures and actual reproduced smoke outcome/reload receipts using the manifests; do not assume different-platform training is bitwise identical.
- M2 archived development baselines on 100 shared scenarios: stationary 35%, random 29%, greedy 81%, rush 75%, angle 56%. These are prevention, not all shot saves. Check actual recorded counts, no routine misses/truncations, and the smoke manifests' actual steps, bank IDs and reload parity.
- Verify M2 bank isolation: training and development only for smoke. No performance runs using final IDs `[920000000, 920001000)` or held-out IDs `[930000000, 930000500)`. Existing structural unit tests are not official evaluation. Historical results are immutable.
- Local checkpoint binaries are ignored by Git. Validate newly produced smoke checkpoint reloads using existing pipeline receipts; do not claim independent loading of original B3 binaries if unavailable. No full training reproduction required.
- Check `git status --short` after execution. Tracked files must remain unchanged before adding your report. Report any unexpected modifications and restore only your own accidental changes after inspecting the diff.

## 4. Deliverable and acceptance criteria

Create only `docs/qa/konark_reproduction.md` and, if useful, a small machine-readable `results/qa/konark_summary.json`. These are review evidence, not new canonical results. Include:

- Base commit, branch, date, machine and dependency details.
- Exact commands, exit codes, timings, test counts/warnings/failures, fresh-kernel notebook status and smoke reload evidence.
- Table: check / expected / observed / pass, fail or blocked / supporting log excerpt or local artifact path. Separate reproducibility of archived arithmetic from fresh execution.
- Concise list of defects and recommended fixes for coordinator review, severity, reproducible steps. No fixes implemented.
- Explicit statement of no long training, no reserved performance evaluation and no tracked source/governance changes. State any deviation instead of claiming a pass.
- Suggested TODO updates (in report only).

Keep logs, full executed notebook copies and checkpoint files under ignored `artifacts/`; send requested logs separately if needed. Sanitize paths/credentials. Do not commit raw data or large files.

```sh
git add docs/qa/konark_reproduction.md
# If created, also stage results/qa/konark_summary.json explicitly.
git diff --cached --stat
git diff --cached --name-only
git commit -m 'Record independent integrated repository QA'
git push -u origin qa-konark-reproduction
git rev-parse HEAD
```

Verify the remote branch SHA matches the local commit (`git ls-remote origin refs/heads/qa-konark-reproduction`). Send Konark's coordinator the branch link, SHA, short results summary and blockers. Stop for review; do not merge or start official experiments.

## 5. Scope boundary

This task supports Coordinator 02 without deciding any scientific settings. Approved development recipes are B3 transformed Gaussian PPO (128×128 actor/critic, rollout 2048, lambda .95), existing sparse SAC, common gamma .99, unchanged physical parameters and all five heuristics. The default historical readiness smoke runs are not the official B3 experiment. Do not introduce new tests requiring a policy change, tune GAE, change the environment, implement BC/IQL, or choose official seed/budget/evaluation settings. A failed check honestly documented is more useful than an unsupported pass.

## Coordination with M3 preparation (December 3)

Coordinator 02 has proposed a separate M3 implementation and preflight branch. Your QA targets the pinned integrated M2 checkpoint, not that evolving branch. Prioritize clean install, existing regression suite and notebook checks; historical 4,096-step smoke runs are bounded reproduction only. Do not implement the M3 runner or repeat its new B3/SAC smoke tests. Do not wait for M3, and do not gate the official work on your report unless you identify a concrete validity defect. The existing test suite may check bank membership/rejection and analytical fixtures without running official reserved performance evaluations. If uncertain about a notebook cell, inspect it first and report a blocker rather than risk executing reserved scenarios or a long run. The handoff may now be hosted on a newer docs-only main commit; the original integrated a9b3bf9 base remains intentionally pinned. Send branch SHA and actual results for Coordinator 02 review.

## Additional bounded technical task — reference observation and feature-readiness audit

Complete the independent QA first and push its report even if this secondary task is unfinished. Then add a short subsection to `docs/qa/konark_reproduction.md` titled "Future observation/control readiness (design only)".

- Inspect the pinned IIT Kanpur source, `docs/REPLICATION_AUDIT.md`, our reference implementation and `src/football_rl/env.py`. Reconcile the historical 47 flattened inputs (four coordinates + 36-category counter one-hot + seven-category signed-streak one-hot) with the six scalar reference state and current enhanced 14-field observation. Identify precisely what the old counter and streak represent and why their representation is not an extra 47 physical measurements or a directly transferable feature set.
- Produce a compact table of current observable fields, hidden opponent variables, existing actuator state, and potential causal features derived only from present/past observations (e.g. relative position/velocity, previous action, short observation history, estimated heading change). For each proposed feature: shape/units, derivation, reset/masking, leakage risk, and plausible benefit. Explain which are redundant deterministic transforms of present observations and which require memory. Do not expose hidden aim, sampled release threshold, opponent identity if unavailable in observation, or future states.
- Suggest one smallest future representation ablation (unchanged physics/action/reward, compare current observation against one explicitly causal alternative) and test/seed-isolation requirements. Do not implement an observation wrapper, change dimensionality, add recurrence, collect rollouts, or retrain. No recommendation is binding.
- If capacity remains, independently check compact archived manifest/ledger consistency on a sample and report discrepancies, not a duplicate exhaustive audit. If QA identifies a blocking defect, report immediately and skip optional work.

This subsection is optional groundwork, not a requirement for M3. Use at most a concise 1–2 page equivalent. Do not delay QA for it.
