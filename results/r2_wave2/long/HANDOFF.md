# R2c protected-window CPU registration

**Status.** The eight-cell scientific worker and ledger readback are implemented. The long allocation is held for an owner-released, AC-powered Apple M1 CPU window. The current short-window exposure is zero for this job. Physical IDs, seed roles, pair order, checkpoint schedules and endpoint contrasts follow the original plan. [Original design](https://github.com/assortedsphinx6/football-1v1-rl/blob/9cb45ccf014461bbc6a4d60634a280b154c5f4aa/results/r2/r2c/DESIGN.md) · [Fixed plan](plan.json) · [Sealed inputs](registration.json)

## Comparison and custody

Use the two original initialization seeds crossed with the two original episode-reset streams, four distinct paired online seeds, one serial worker and the same CPU backend throughout each pair. Each algorithm starts from its fresh native policy, optimizer and replay/rollout storage. Execute native transformed B3 PPO and native sparse SAC without pretraining. Each cell receives 409,600 actual training transitions. Preserve full native deployment/optimizer checkpoints at 0, 102,400, 204,800, 307,200 and 409,600. Log reset IDs and outcomes by step, actual submitted actions before radial projection, PPO optimized and read rows (including KL skips), native SAC actor/critic/temperature steps, replay draws and first-discovery censoring. SAC replay uses a native cyclic buffer; checkpoint files preserve learner and optimizer tensors, while the journal and submitted actions describe collection. No training resumption is part of the protocol.

All retrospective assessments run after fixed training for all eight cells. Every checkpoint uses the same 100 balanced diagnostic starts. Both midpoint and final snapshots use the same 200 IID and 100 adaptive starts. Require 4,000 diagnostics, 3,200 IID and 1,600 adaptive encounters, 3,276,800 training steps, ≤1,408,000 evaluation steps and ≤4,684,800 combined. Every checkpoint is reloaded and authenticated against its state and optimizer identity. Raw assessment actions and outcomes are retained. Duplicate, missing and foreign starts invalidate the readback.

The primary is the equal-pair IID prevention gain from 204,800 to 409,600 for SAC minus that gain for PPO. Report each pair, both constituent budget gains, SAC-minus-PPO endpoints, adaptive prevention, interception, start-level retention, discoveries and complete counts. Report truncation bounds, including terminal goals/misses and truncations in the assigned denominator. The 20,000-draw conditional whole-ID bootstrap keeps budgets, algorithms and pairs together; IID resamples within direct/dribbling strata. Four pair contrasts cross only two independent initialization levels. Absolute step-zero, midpoint and endpoint measures retain their own populations. [Readback source](readback.py)

**Final benchmark controls.** Every pair receives a unique cell directory and complete trained native models, configuration and contract hashes, initialization and RNG witnesses, and hashed training/terminal ledgers. A V2 comparison can use these **matched V1 controls** only if its predeclared algorithm, initialization, reset/online streams, state/action/reward semantics being held fixed, training budget, checkpoint and paired physical assessment population agree. Require explicit authority to reuse the same physical IDs across the intended V1/V2 contrast before that future exercise. Record matching keys and any intentional V2 hook difference. Changes to training or assessment definitions require separately registered contemporaneous controls. A frozen V1 actor deployed in V2 measures transfer. A freshly trained V2 actor measures adaptation. Neither this registration nor the endpoint ranking alone releases a final retraining campaign.

## Window and invocation

The accepted replacement R6 benchmark measured M1 CPU PPO 2,123.91 and SAC 287.45 training steps/s, and PPO 4,847.75 and SAC 4,225.10 eval steps/s. Its CPU planning projection is **11,414.56 s (3.17 h)** including 50% allowance. Instrumented slower-SAC sensitivity is **about 14,940 s (4.15 h)**. MPS projected 88,660 s with margin. It shares host memory and supplies no second worker. These projections exclude waiting for the host. The ceiling remains 21,600 seconds both cumulative worker and calendar. Reserve at least 2 GiB free RAM/disk at entry, 2 GiB RAM per new cell and 1 GiB minimum remaining disk per cell. R6 controls the AC/resource watchdog, hard shutdown, single foreground process group and exclusive long-lane grant. [Accepted measured throughput](https://github.com/assortedsphinx6/football-1v1-rl/blob/5ab07ed/results/r6_compute/pilot_summary.json)

R7 confirms the original R2c namespace hold. R7 registration and an R6 grant must pin this checkout's exact commit, registration hash, runner, allowlist, argument and one exclusive receipt path. The grant's runner is `results/r2_wave2/long/runner.py`, the argument list is `["--protected-window"]`, and the exclusive scientific namespace is `artifacts/r2c-long-v1`. The runner checks the R6 enter event for its PID and process start time and enforces the long lane. Direct execution cannot substitute for R6 dispatch. A failed or interrupted attempt preserves its files, consumes the claim and cannot automatically restart.

Following separate release, the one dispatch command, from the QA worktree, is

```sh
../football-1v1-rl/.venv/bin/python -IB results/wave2_qa/schedule.py run r2c
```

From the scientific worktree, these commands are read-only with respect to empirical allocation. The first validates sealed sources and runtime. The second works on completed artifacts only.

```sh
../football-1v1-rl/.venv/bin/python -IB results/r2_wave2/long/runner.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ../football-1v1-rl/.venv/bin/python -IB results/r2_wave2/long/readback.py artifacts/r2c-long-v1
```

The preparation fixture creates eight native **untrained** checkpoints and tests exact deterministic action parity on 11 manufactured observation vectors per checkpoint. It then verifies all eight full schedules and 8,800 fabricated terminal records against a known +50 pp interaction, rejects an injected duplicate and rejects entry without a protected grant. No physical scenarios or empirical optimizer updates are used. [Mechanical fixture](mechanical.py) · [Mechanical receipt](mechanical.json)
