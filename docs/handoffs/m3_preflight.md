# M3 preflight handoff · December 3, 2026

> **Historical handoff.** The owner subsequently accepted M3 and M4. The six training runs and the single reserved evaluation described below are complete. [Accepted baseline](../../README.md#scientific-baseline--december-4) · [December 6 master checklist](https://github.com/assortedsphinx6/football-1v1-rl/blob/ffa9888e371656729f96091089d5ba4acf1524e4/TODO.md)

**Coordinator decision requested.** Review proposed configuration `m3-official-v1` and the two bounded smoke runs. The freeze decision, six official runs and subsequent frozen-policy evaluation await separate owner authorization.

## Checkout and change inventory

Branch `phase-m3-official-experiments` uses the requested base `a9b3bf94dad40ea7fea345ebc8e663fa54670b0c`. The clean implementation used for the smokes is `69250f42f985821fedf6433878417c04a140204d`. Remote HEAD and main both resolved to `115a60260e3e9a7061dbe4bf836fee25e407da4b`. The two intervening commits changed only the owner tracker and three teammate handoffs. A new sibling clone kept the named base and left the existing M2 worker checkout and its ignored artifacts in place.

| File | Purpose |
|---|---|
| [configs/m3_official.json](../../configs/m3_official.json) | Fully resolved physical parameters, tensor interfaces, sparse outcomes, learner recipes, banks and schedules |
| [src/football_rl/official.py](../../src/football_rl/official.py) | Three explicit execution modes, fresh output directories, evidence collection and complete-set gate |
| [src/football_rl/training.py](../../src/football_rl/training.py) | Reuse the five existing heuristic factories and instrument development evaluation. Preserve Python, NumPy and CPU Torch randomness around SB3 checkpoint reconstruction. |
| [tests/test_m3.py](../../tests/test_m3.py) | Six regression cases for archived recipes, interfaces, model reload, RNG/parameter mutation detection, safe default, output reuse and incomplete sets |
| [tests/m3_preflight_guard.py](../../tests/m3_preflight_guard.py) | Reproducible test, checker and smoke entry points with a guard on reserved environment construction and physical scenario sampling |
| [results/m3_preflight/manifest.json](../../results/m3_preflight/manifest.json) | Resolved provenance, per-checkpoint outcomes/counters, guard counts, historical checks, collision audit and file digests |
| [PPO ledger](../../results/m3_preflight/ppo-s907-episodes.csv.gz) and [SAC ledger](../../results/m3_preflight/sac-s907-episodes.csv.gz) | Compressed, byte-verified copies of the 391 outcome rows per learner |
| This handoff | Review decision, run commands and evidence |

## Proposed official experiment

Each learner starts fresh at each policy/stream pair `(0,38101)`, `(1,38102)`, `(2,38103)`. CPU, one Torch thread, one environment, 204,800 actual interactions per run. The default training sampler draws integer IDs uniformly with replacement. Even IDs give direct opponents and odd IDs give dribbling opponents, each with probability 0.5. Deterministic development evaluation uses all 100 IDs at initialization and every 20,480 transitions through 204,800, giving 11 evaluations per run. The fixed endpoint is the only checkpoint eligible for final evaluation.

| Setting | PPO | SAC |
|---|---|---|
| Implementation | TransformedPPO, TransformedPolicy, LatentRolloutBuffer | SB3 SAC, MlpPolicy (SACPolicy), ReplayBuffer |
| Networks | Separate 128 × 128 actor and critic, tested A2 tanh-normal action and stored latent likelihood | 32 × 32 actor and twin critics |
| Optimizer | LR 0.0003, rollout 2,048, batch 256, 10 epochs, clip 0.05, target KL 0.03 | LR 0.0003, replay 100,000, learning starts 512, batch 64, train frequency 1 step, 1 gradient step |
| Returns and regularization | Gamma 0.99, GAE 0.95, transformed entropy coefficient 0.01, value coefficient 0.5, gradient norm cap 0.5 | Gamma 0.99, tau 0.005, target update interval 1, automatic entropy coefficient and target entropy |
| Exploration | Independent transformed noise, gSDE disabled | gSDE disabled, historical SAC exploration |

B3 matches the shallow merge of its actual sandbox condition over the referenced readiness base and both archived B3 runs at seeds 17 and 23. Sparse SAC matches the completed seed-23 replication, including its effective disabled state-dependent exploration. SB3 2.7.1 supplies the inherited library defaults. The JSON and source hashes specify the physical configuration, 14 normalized float32 observations, two bounded float32 action components and shared actuator. Sparse base reward is +1 for save, interception or miss, −1 for goal and zero for ongoing or technical truncation. All five observation-only heuristics use their existing implementations. The random heuristic uses seed 3901.

| Bank | Half-open ID interval | Allocation |
|---|---|---|
| Training | [1000000, 901000000) | Equal-probability direct/dribbling draws |
| Development | [910000000, 910000100) | 50 direct and 50 dribbling |
| Reserved final IID | [920000000, 920001000) | 500 direct and 500 dribbling |
| Reserved adaptive | [930000000, 930000500) | 500 adaptive |

## Integrated preflight

Python 3.11.4. All 11 exact build, runtime and demo pins matched. Pip reported “No broken requirements found.” A sandboxed dependency download initially failed DNS resolution. The approved PyPI install completed in the new local virtual environment. The package, tests and coordinator checks ran from the isolated clone.

**115 passed, 0 failed, 0 skipped, 1 warning in 26.59 seconds.** The previous 109 cases and six M3 cases ran together. Gymnasium warned when the historical shaping test intentionally passed a wrapped PotentialReward environment to its checker. Standalone Gymnasium and SB3 checks passed on development and training environments with zero warnings. Existing tests covered actual PPO timeout bootstrapping, SAC replay timeout masks, final observations, forced truncation and true termination. Historical analytical adaptive fixtures used ID 42 outside all experiment banks.

| Smoke, policy 907 / stream 38199 | Actual training transitions | Training / development seconds | Actual optimizer counters at 2,048 → 4,096 | Reload action parity |
|---|---:|---:|---|---:|
| PPO | 4,096 | 2.471 / 3.551 | Shared actor/value Adam 80 → 160. SB3 recorded 20 epochs at the endpoint. | 56/56 |
| SAC | 4,096 | 14.498 / 4.330 | Actor, twin-critic and temperature Adam each 1,536 → 3,584. SB3 recorded 3,584 updates. | 56/56 |

The clocks time learning and the 100-episode development passes separately. Checkpoint I/O, reload parity and manifest checks are outside these clocks. At each of 0, 2,048 and 4,096 steps, Python, NumPy, Torch CPU, training environment RNG, action-space RNG, queued seed and learner parameter fingerprints matched across evaluation. All training and development actions and all checked parameters were finite. Both reloaded checkpoints matched the original learner parameter digest, optimizer counters, model/policy/buffer classes and deterministic actions over the first development encounter.

**Episode accounting.** Each learner finished 90 training episodes and had one open episode at its budget. PPO recorded 64 goals and 26 saves, covering 4,079 completed steps and 17 open steps. SAC recorded 60 goals and 30 saves, covering 4,087 completed steps and 9 open steps. Both had zero technical truncations. Each evaluation point reused the same 100 ordered IDs, yielding 300 outcome rows and 12,986 development transitions for PPO, 13,066 for SAC. Each algorithm also used one development encounter for reload parity. Smoke outcomes are implementation evidence only.

**Isolation and collisions.** The smoke guard counted 182 training and 602 development scenario constructions and zero attempts to construct a reserved environment or scenario. The standalone checkers and complete suite also had zero reserved attempts. The ledgers matched the independent integer draws for stream 38199 exactly. Both algorithms saw 38 direct and 53 dribbling training encounters including the open tail. They intentionally shared all 91 IDs in the same order. There were zero within-run duplicates. Comparison with archived training IDs from streams 27183, 27184 and 27185 found zero unexpected overlaps. Official streams have no observed training draws yet. Their manifests will retain repeats and cross-stream collisions.

**Historical integrity.** All 74 tracked historical config, results, notebook and protected paths checked byte-for-byte against the base. The M1 manifest experiment matches its historical config, the three golden trajectory cases passed, and the existing local M1 checkpoint matches its archived SHA-256 `970803fc6c2837bdf9edf9a6754f281a5536b7a31a38a3a0af8d9b1d61600fb5`.

## Reproduction and later execution

From the repository root, use Python 3.11 and a local environment. Supply fresh output and guard-log paths for an independently authorized reproduction. The commands below reproduce the completed preflight. The committed guard is byte-identical to the one used under `artifacts/m3-preflight-review/`.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install 'setuptools==80.9.0' -e '.[demo]'
.venv/bin/python -m pip check
mkdir -p artifacts/review-reproduction
export MPLCONFIGDIR="$PWD/artifacts/mpl" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python tests/m3_preflight_guard.py pytest artifacts/review-reproduction/pytest-banks.json
.venv/bin/python tests/m3_preflight_guard.py checkers artifacts/review-reproduction/checker-banks.json
.venv/bin/python tests/m3_preflight_guard.py smoke artifacts/review-reproduction/smoke-banks.json artifacts/m3-official-v1/preflight-reproduction
```

The smoke harness calls `python -m football_rl.official preflight --output DIRECTORY` through its Python entry point. Calling the module without arguments prints help. Existing output paths cause an error before training starts.

**Proposed official invocation, after separate owner authorization.** One serial CPU worker runs the six fresh cells. A failed attempt leaves its completed artifacts in place and cannot emit a complete set manifest.

```sh
.venv/bin/python -m football_rl.official official --output artifacts/m3-official-v1/official-01
```

**Subsequent final invocation, after the coordinator reviews the complete six-checkpoint set and the owner authorizes reserved evaluation.** Supply the reviewed SHA-256 of the official set manifest. The gate validates the official config, source and dependency provenance, six identities and endpoints, ledgers, checkpoint bytes, parameters and optimizer counters before constructing the first reserved environment. Preflight exercised rejection of a smoke set and of an incomplete official set. Successful final evaluation remains unexecuted.

```sh
.venv/bin/python -m football_rl.official final \
  --frozen-set artifacts/m3-official-v1/official-01 \
  --set-sha256 "$REVIEWED_OFFICIAL_SET_SHA256" \
  --output artifacts/m3-official-v1/final-01
```

## Artifact verification

The original checkpoints, outcome CSVs and run manifests are under `artifacts/m3-official-v1/preflight-907/{ppo-s907,sac-s907}/`. Raw test, checker, install and reconciliation evidence is under `artifacts/m3-preflight-review/`. The tracked evidence manifest includes the SHA-256 of each original file, per-file source hashes, installed pins and complete endpoint checks. The checkpoint binaries remain in the isolated local checkout.

| Artifact | SHA-256 |
|---|---|
| Official config | `ad054ab63c9de8fc16b48281a61e4786447e6248c821c9b41655764d706d6644` |
| PPO checkpoint | `89dd1fe398ddce59bb40af950abe302f99f48b0d693c5cc40e755ae86417273e` |
| SAC checkpoint | `f789946ad5b176d0684d9fbac16a52a462bc51369f78901861ee6b34fb98b4ff` |
| Smoke set | `c6cdab90a272015519ab56aa691778435496d4388ad8c4a55d8d455c9f651371` |
| Smoke provenance | `f0e766108536c7b866e15dac47bfc8df987a96f1c756404b66d6617a231ad278` |
| Tracked review manifest | `3815df5348b9c9ccb533692b60336f379d5b6dc40e6824558586cf8d9ce8a45b` |
| PPO compressed ledger | `3281a331c605c68a343976cce3956033489697987299f2acb5a283e06b0a2186` |
| SAC compressed ledger | `10694b232bd9c5ee648f6dead629d3e251098325c07a5f431c4d97b71752b354` |

## Proposed owner tracker updates

- Record the proposed executable M3 configuration, paired seeds, matched budget, development schedule and fixed checkpoint rule as implemented and preflight-verified.
- Record the integrated suite, environment checkers, two 4,096-transition smoke runs and independent episode/hash reconciliation as complete.
- Leave configuration freeze, official-run authorization, all six official runs and frozen final IID/adaptive evaluation open for the appropriate owner decisions. M4 remains at its existing gate.
