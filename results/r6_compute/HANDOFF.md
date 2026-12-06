# R6 reproduction and hardware readiness

**R6 v1 stopped before its first scenario.** After R2a exited, one verified local M1 passed the host gate. The CPU worker queried free disk at the prospective PPO directory before creating it. The external supervisor stopped the allocation after 35.33 seconds. Actual counts were zero training transitions, zero optimizer steps and zero evaluation encounters. Neither CPU nor MPS has a v1 training rate. All four planned cells are closed under the one-shot protocol. The worktree is `football-1v1-rl-r6`, branch `qa-r6-compute-readiness`. [Failure receipt](launch_v1/readback.json) · [Draft PR](https://github.com/assortedsphinx6/football-1v1-rl/pull/4)


## Hardware and runtime

| Resource | Verified locally |
|---|---|
| Host | Apple M1, eight physical/logical CPU cores, seven GPU cores, Metal 4, macOS 26.3 arm64 |
| Memory and storage at inventory | 16 GiB unified RAM, 3.27 GiB available. 460.43 GiB filesystem, 41.32 GiB free. CPU and GPU share this host and memory budget. |
| Runtime | CPython 3.11.4, Torch 2.9.1, NumPy 2.2.6 with Accelerate, SB3 2.7.1, Gymnasium 1.2.2, setuptools 80.9.0. Fresh venv with all pinned demo dependencies, `pip check` clean. |
| Native backend checks | CPU and MPS each constructed both learners, ran forward/backward on synthetic tensors and reloaded both untrained checkpoints with equal tensors and deterministic actions. Zero simulator calls or Adam steps. CUDA unavailable. |
| Other capacity | The user restricted R6 to verified local capacity. No Windows 11, Linux or second local physical worker was available. Prior Windows Server evidence is recorded below. |

The monitor observed R2a, R3, R4a and R5a workers at different times. The registered host gate requires AC, ≥2 GiB available RAM/disk at entry, process visibility, and absence of competing experiment workers. Mid-run floors and watchdog are specified in the protocol. Reserve one R2c worker on this host after active studies finish. [Inventory](inventory.json) · [Resource gate and allocation](PROTOCOL.md)

## Independent clean-clone QA

Checked out integrated source `d52115ef8ea5f57d29f14c58648bddca849f5d88` in an independent clone from GitHub, installed the exact pinned environment, and registered a venv-local notebook kernel. All seven tracked output sequences matched the frozen scientific checkpoint `27527610ce9f31cf62d5ba95ccd2f526e74a1114`. This compares canonical output objects, including stored MIME payloads. Separate fresh kernels executed the safe views below with enhanced simulator construction, scenario generation, reset, step and network downloads blocked. The independent clone finished with a clean tracked tree. [Per-cell output identities and indices](notebooks.json) · [Replay driver](notebooks.py)

| Notebook | Fresh evidence and limits |
|---|---|
| 00 reference | All six code cells matched stored outputs, including the deterministic 88-step save and 90-step goal fixtures. |
| 01 end to end | Checked config and pitch cells, independent saved-ledger episode census, steps and outcome counts per bank/policy, and replay witness. PPO prevented 34/128 on the archived panel. The manifest records 4,096 training transitions and 45 reload comparisons. JSON list rendering differed from historical Python tuple rendering in the pitch table. Live training, historical scenario replay and notebook-launched pytest were omitted. |
| 02 M2 readiness archive | Executed 31 of 33 code cells, including the full saved action, optimization, reward and diagnostic analyses. Compared actual transition sums, opponent and scenario identity, recorded outcomes and optimizer ledgers. Thirty regenerated outputs matched exactly. The clean clone reported private reward checkpoints absent. The two omitted cells run development rollouts and fresh learning. |
| 02 online learning | All six code cells and regenerated outputs matched, including the saved M3 learning curves and optimizer-work summaries. |
| 03 evaluation | All seven cells and outputs matched. The arithmetic used the archived episode ledger. |
| 04 offline learning | All eight cells and outputs matched, including M4 dataset coverage and BC/IQL comparison tables. |
| 05 data calibration | Recomputed the StatsBomb and Metrica analyses from cached public data with downloads blocked. All four public-data cell outputs matched. Reused the authenticated development summary to assemble the recommendation and manifest. Omitted both live development-simulation cells. Rendered tuples/lists, local Python version, elapsed time and ignored output paths explain presentation differences. The only exact JSON difference was Python 3.11.14 → 3.11.4. [Manifest comparison](calibration.json) |

Six bounded pytest cases passed in 39.57 s (checkout/LF, calibration output/provenance, M3 comparison and M4 static deployment). The original M3 official and final verifiers authenticated all 13 CSVs in exact mode. The M4 dataset, strict original fit and saved final verifiers each exited 0. Clean-clone verification uses the archived M3 ledger and run manifests. Historical private M3 checkpoints require their original artifact directories.

## Artifact bytes, numerical inference and stochastic learning

The clean-clone CPU verifier authenticated all six fitted checkpoints, tensor bytes, optimizer counters, historical minibatch draws, regenerated initial states and prediction bytes. Maximum action error was zero over 6 × 11,433 archived observations. After native MPS transfer each restored actor tensor digest still matched. All six GPU action arrays differed in bytes and passed the original Torch float32 comparison, atol 1e-5 and rtol 1.3e-6. BC maximum absolute errors by seed were 5.0664e-7, 4.7684e-7 and 5.3644e-7. IQL gave 4.1723e-7 for each seed. This check covers fixed-actor inference. Same-seed online learning requires its own transition census, initialization, endpoint and probe comparison. [CPU and MPS receipts](m4_backend.json)

Previous native hosted Windows Server 2022 x64 CPU QA passed 148 guarded plus two static cases, with six exact restored checkpoint/tensor identities and maximum action difference 5.36441803e-7. Regenerated initialization and prediction hashes differed for all six models. Konark's Windows 11 report predates the corrections. No fresh Windows 11, hosted Windows, Linux or CUDA execution took place in R6. No cross-platform full-training replication was authorized. [Earlier Mac/Windows evidence including two failed CI readbacks](../../docs/qa/portability.md) · [Successful hosted Windows job](https://github.com/assortedsphinx6/football-1v1-rl/actions/runs/47687662547/job/146202772693)

B1 measured 34.2°, 76.5° and 42.5° actor-gradient rotations on 9,245 fixed training rows despite ESS/N around 0.988. This evidence corrects the near-uniform-weight interpretation and leaves historical training causality unresolved. [Accepted B1 analysis](https://github.com/assortedsphinx6/football-1v1-rl/blob/a5a0eca886d70e7cf4ac2955f12b09e99036c721/results/m3_failure_modes/gate_b1/INTERPRETATION.md)

## Independent R5 verification

Verified the requested collector revision `de386144dc908126b4dc4c843a014fa232939698` in a separate clean clone. Repeated on a direct GitHub clean clone at the published R5 release `e1974b05d261f836daa9e90cd569a877d80359d9`. Both started with no private artifact directory or historical action-sandbox ZIP. The R5 inventory entry point reproduced the original inventory digest, 20,366 unique exclusions, all 25 expanded member hashes, 4,621 distinct member IDs and the exact 300-row historical plan. Both rejected single mutations to a member, exclusion snapshot, inventory JSON, plan JSON and assignment list. The independently checked 1,500 prospective assignments span 600 starts with 300 rows/120 starts nested, exact group/opponent/split counts and no frozen exclusion overlap. Simulator construction, scenario generation, reset, step and scientific collection were guarded. Both clones ended clean. Three additional R5 synthetic allocation, submitted-action/truncation and paired-readback regressions passed in 5.53 s. The historical collector still requires its original ZIP. R5 owns scientific collection and fits. [Collector receipt](r5_readback.json) · [Published release receipt](r5_release_readback.json)

## One-shot launch readback

Prospective registration commit `64f4f9e34e42b48532d6efac36b7d52076018fd3` precedes launch. The execution checkout at `2832fedd0d463de0966d6128214d4d3b21806593` matched all 43 sealed inputs. The final namespace scan inspected 908 Git blobs, 847 ZIP members and 6,884 local files. R7 also referenced the R6 RNG in a rejected-range test. The only new hits since the preceding scan were copies of the owner's R6 reservations. Unknown private coverage remains open. The launch used 3.62 GiB available memory, 41.21 GiB free disk, AC and zero detected competing research workers at entry. [Registration and seeds](https://github.com/assortedsphinx6/football-1v1-rl/tree/64f4f9e34e42b48532d6efac36b7d52076018fd3/results/r6_compute) · [Entry scan](launch_v1/namespace_entry.json) · [Hardware and thread settings](launch_v1/hardware.json)

The readback reconciles the exclusive entry, process samples, worker traceback and supervisor exit. The cell-level storage check ran before simulator construction, model construction, training reset and evaluation. There is no cell directory, reset journal, model or checkpoint. The MPS slot never opened. Cell training and evaluation durations and rates are undefined. The 35.33 s include child interpreter, font cache and framework initialization through failure. The corrected check queries the existing slot directory and still requires 2 GiB free and an exclusive new child directory. Three bounded regression cases passed in 2.60 s, exercising both algorithm names, duplicate directory rejection and low disk before artifact creation. The published R5 result tip fe0be03 retains the tested collector and allocation bytes from e1974b0. This fix invalidates the old executable digest. Reusing the old registration is prohibited. [Traceback with checkout path shortened](launch_v1/traceback.txt) · [Supervisor exit](launch_v1/stopped.json) · [Regression tests](test_cell_entry.py)

## R2c scheduling

R2c proposes four pairs of 409,600 actual transitions per arm, 3,276,800 total, plus 8,800 evaluation encounters (≤1,408,000 steps). Each pair must keep both arms on the same physical machine, OS, backend and numerical thread settings for its full duration. Use the registered crossed reset/initialization design, native online seeds, paired evaluation starts, fixed checkpoint order and fresh output custody. [R2c proposal and seeds](https://github.com/assortedsphinx6/football-1v1-rl/blob/9cb45ccf014461bbc6a4d60634a280b154c5f4aa/results/r2/r2c/plan.json)

| Pair | Init / reset / online seed suffixes (add 2031300000) | Execution order | One verified host |
|---|---|---|---|
| 1 | 1 / 101 / 201 | PPO → SAC | Serial slot 1 |
| 2 | 2 / 102 / 202 | SAC → PPO | Serial slot 2 |
| 3 | 1 / 102 / 203 | SAC → PPO | Serial slot 3 |
| 4 | 2 / 101 / 204 | PPO → SAC | Serial slot 4 |

Use the same backend for the four serial pairs. On two independently qualified machines, assign pairs 1+2 to A and 3+4 to B. Each machine then has both init levels, both reset levels and both arm orders. Machine and init×reset interaction remain confounded. A four-machine split of one pair per machine confounds each cell with its device. It would need additional replication or a justified timing decision. A CPU and integrated GPU on one M1 do not supply two independent slots.

Historical M3 aggregate rates were 2,297.48 PPO and 279.60 SAC training transitions/s. R2c's historical estimate is 6,573 s serial training, or 10,053 s using its slower instrumented SAC rate, plus up to 319 s evaluation at the historical rates. These are planning references. The failed R6 v1 launch supplies no measured R2c rate or CPU/MPS speed ratio. Historical timings alone leave the 21,600 s aggregate worker and calendar ceilings unverified on the current host. A separate R2c decision needs a current paired timing receipt, mature SAC update duty, checkpoint/diagnostic overhead, free worker time, RAM and disk. Keep the same pair together if a device is unavailable. Hold the allocation if the remaining window cannot support the whole panel.

## Historical reference feasibility

The existing reference notebook verifies deterministic mechanics. The audited legacy trainer uses Tianshou 0.4.4, the older Gym API, a different NumPy range, and global RNGs in Smurves 1.0.1. The legacy Smurve generator previously failed on both local NumPy versions. Reproducing historical learning would need a separate compatible environment, attributable inputs, independently verified scenario and policy state, and authorization. No verified historical SAC score or modern Smurve reproduction is available here. [Reference audit](../../docs/REPLICATION_AUDIT.md)

## Verification commands

For each clean clone set the working directory to its root. Use the documented pinned Python 3.11 environment. R6's scripts live on the QA branch and the target clone supplies the project imports.

```sh
python -m pip check
python -m pytest -q tests/test_qa_portability.py results/m4_final/test_static.py
python -m football_rl.qa.m4 --require-original-bytes
python results/m3_official/verify.py
python results/m3_final/verify.py
python results/m4_dataset/verify.py
python results/m4_fits/verify.py
python results/m4_final/verify.py
python -m ipykernel install --sys-prefix --name football-r6
python "$R6/results/r6_compute/notebooks.py" "$PWD" "$PUBLIC_CALIBRATION_CACHE"
PYTHONPATH="$PWD/src" PYTORCH_ENABLE_MPS_FALLBACK=0 python "$R6/results/r6_compute/m4_backend.py"
```

From either named clean R5 checkout use `PYTHONPATH="$PWD/src" python "$R6/results/r6_compute/check_r5.py"`. The three additional tests run on the release checkout with `PYTHONPATH="$PWD/src" python -m pytest -q tests/test_r5_portable.py tests/test_r5_readback.py`. From the R6 worktree the read-only command `python results/r6_compute/supervise.py --check` reports eligibility. The published registration digest is `1e83334989c4cacd630be642859bf21a134f9e1f1ea9bfff67022cfdc1c2c9a4`.

**Owner checklist disposition.** Record integrated clean-clone QA, R5 inventory and local backend inference as verified. Record R6 v1 throughput as consumed before the first cell, with four unexecuted cells. Keep R2c throughput qualification, a full corrected Windows 11 run and multi-machine training open.
