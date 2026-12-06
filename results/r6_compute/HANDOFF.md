# R6 reproduction and hardware readiness

**The separately authorized local replacement completed all four cells.** On one Apple M1, CPU trained PPO at 2,124 and SAC at 287 transitions/s. Native MPS achieved 158 and 41 transitions/s respectively with the same optimizer counts. For the proposed four-pair R2c design, schedule a single CPU worker. The estimate with a 50% planning margin is 3.17 hours on CPU and 24.63 hours on MPS. R2c still requires a separate owner release and an available host window. [Measured clocks and projections](pilot_summary.json) · [Draft PR](https://github.com/assortedsphinx6/football-1v1-rl/pull/4)

The first launch stopped before simulator or optimizer access. Its 35.33 seconds remain charged. The disjoint replacement took 180.52 seconds including independent native checkpoint and ledger readback, for **215.85 seconds cumulative**. The isolated worktree is `football-1v1-rl-r6` on `qa-r6-compute-readiness`. [Consumed failure](launch_v1/readback.json) · [Replacement registration](registration.json)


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

Verified the requested collector revision `de386144dc908126b4dc4c843a014fa232939698` in a separate clean clone. Repeated on a direct GitHub clean clone at the published R5 release `e1974b05d261f836daa9e90cd569a877d80359d9`. Both started with no private artifact directory or historical action-sandbox ZIP. The R5 inventory entry point reproduced the original inventory digest, 20,366 unique exclusions, all 25 expanded member hashes, 4,621 distinct member IDs and the exact 300-row historical plan. Both rejected single mutations to a member, exclusion snapshot, inventory JSON, plan JSON and assignment list. The independently checked 1,500 prospective assignments span 600 starts with 300 rows/120 starts nested, exact group/opponent/split counts and no frozen exclusion overlap. Simulator construction, scenario generation, reset, step and scientific collection were guarded. Both clones ended clean. Three additional R5 synthetic allocation, submitted-action/truncation and paired-readback regressions passed in 5.53 s. The historical collector still requires its original ZIP. The final published R5 result tip `fe0be03` retains the tested collector and allocation bytes. R5 owns scientific collection and fits. [Collector receipt](r5_readback.json) · [Published release receipt](r5_release_readback.json)

## Original consumed launch

Prospective registration commit `64f4f9e34e42b48532d6efac36b7d52076018fd3` precedes launch. The execution checkout at `2832fedd0d463de0966d6128214d4d3b21806593` matched all 43 sealed inputs. The final namespace scan inspected 908 Git blobs, 847 ZIP members and 6,884 local files. R7 also referenced the R6 RNG in a rejected-range test. The only new hits since the preceding scan were copies of the owner's R6 reservations. Unknown private coverage remains open. The launch used 3.62 GiB available memory, 41.21 GiB free disk, AC and zero detected competing research workers at entry. [Registration and seeds](https://github.com/assortedsphinx6/football-1v1-rl/tree/64f4f9e34e42b48532d6efac36b7d52076018fd3/results/r6_compute) · [Entry scan](launch_v1/namespace_entry.json) · [Hardware and thread settings](launch_v1/hardware.json)

The readback reconciles the exclusive entry, process samples, worker traceback and supervisor exit. The cell-level storage check ran before simulator construction, model construction, training reset and evaluation. There is no cell directory, reset journal, model or checkpoint. The MPS slot never opened. Cell training and evaluation durations and rates are undefined. The 35.33 s include child interpreter, font cache and framework initialization through failure. The corrected check queries the existing slot directory and still requires 2 GiB free and an exclusive new child directory. Three bounded regression cases passed in 2.60 s, exercising both algorithm names, duplicate directory rejection and low disk before artifact creation. This fix invalidates the old executable digest. Reusing the old registration is prohibited. [Traceback with checkout path shortened](launch_v1/traceback.txt) · [Supervisor exit](launch_v1/stopped.json) · [Regression tests](test_cell_entry.py)

## Replacement throughput and numerical reproducibility

The replacement ran the published code and 47 sealed inputs at `50a7b2c89cdc2705b3f0060fcf2fdf169b777a13`, seal `7d8e94c5e7ee33762b28b020687b9584bea530647c3e12d7ab3e247128a5b41c`. The updated audit covered 939 Git blobs, 961 archive members and 6,920 local files. Five synthetic regression cases passed in 9.41 s before release. Both backend mechanical checks passed with zero simulator interactions and zero optimizer steps. Policy and PCG64 reset seeds were 2000306111 and 2000306112. Training used [2000025000, 2000050000), CPU evaluation [2000200064, 2000200096) and MPS evaluation [2000200096, 2000200128). The two v2 evaluation panels and every v1/v2 assignment are disjoint. Each matched pair shared its registered panel and training sequence. [Protocol](PROTOCOL.md) · [Namespace audit](namespace.json) · [Source and evidence pins](https://github.com/assortedsphinx6/football-1v1-rl/tree/50a7b2c89cdc2705b3f0060fcf2fdf169b777a13/results/r6_compute)

| Backend / arm, execution order | Train s | Train transitions/s | Eval steps | Eval s | Eval steps/s | Encounters/s | Cell wall s |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU PPO | 1.929 | 2,123.91 | 1,393 | 0.287 | 4,847.75 | 111.36 | 3.221 |
| CPU SAC | 14.249 | 287.45 | 1,389 | 0.329 | 4,225.10 | 97.34 | 14.607 |
| MPS SAC | 99.047 | 41.35 | 1,386 | 3.595 | 385.53 | 8.90 | 104.252 |
| MPS PPO | 25.884 | 158.24 | 1,369 | 3.250 | 421.22 | 9.85 | 29.219 |

Each cell completed exactly 4,096 training transitions and 32 evaluation encounters. All four consumed the same 87 unique training starts in the same order, with 86 completed episodes and a final partial episode. PPO made 160 joint actor/value Adam steps at batch 256 (40,960 optimized row uses) and SB3 reported 20 epochs. SAC used 3,584 shared batches at 64 after 512 warm-up transitions, yielding 229,376 replay draws and 3,584 updates **each** for actor, twin critic and temperature. The three optimizers consume those same batch draws. An independent reader rebuilt each final tensor hash from native checkpoint members, checked **every** stored optimizer counter and reconciled ordered reset journals, terminal rows and actual interaction totals. Cumulative interactions across v1 and v2 were 16,384 training plus 5,537 evaluation steps (21,921 total), with 128 evaluation encounters. [Archive reader](readback.py) · [Four checkpoints, ledgers and raw receipts](pilot-evidence.tar.gz)

CPU and MPS were sequential on the same laptop. Device-slot elapsed times, including worker start and exit, were 42.61 s CPU and 136.33 s MPS. The first process built the matplotlib font cache. Cell wall times include model setup, save/reload, synthetic probes and evaluation. Sampled peak process RSS was 334.6 MiB on CPU and 425.7 MiB on MPS, with at least 3.77 GiB available RAM; process RSS does not capture every unified-memory GPU allocation. AC and the resource gate held. There was one Torch intra-op and inter-op thread, disabled MPS fallback and default stochastic kernels on both devices. These small-network, single-environment results are specific to this host and workload.

| Same algorithm across CPU/MPS | Initial tensor hash | Initial probe max / RMS error | Trained tensor hash | Endpoint probe max / RMS error |
|---|---|---|---|---|
| PPO | Exact | 1.51e-9 / 5.60e-10 | Different | 0.14379 / 0.08433 |
| SAC | Exact | 1.19e-7 / 3.07e-8 | Different | 0.34485 / 0.21831 |

Each native checkpoint restored exactly on its own backend. Fixed-checkpoint inference agreed numerically across devices in the M4 audit. Fresh online endpoints diverged even with the same initialization bytes, reset prefixes and optimizer counts. The 64-observation panel is synthetic, the eval panels differ across devices, and one paired seed supplies no training-population inference or algorithm ranking. [Per-cell digests and comparisons](pilot_summary.json)

## R2c scheduling

R2c proposes four pairs of 409,600 actual transitions per arm, 3,276,800 total, plus 8,800 evaluation encounters (≤1,408,000 steps). Each pair must keep both arms on the same physical machine, OS, backend and numerical thread settings for its full duration. Use the registered crossed reset/initialization design, native online seeds, paired evaluation starts, fixed checkpoint order and fresh output custody. [R2c proposal and seeds](https://github.com/assortedsphinx6/football-1v1-rl/blob/9cb45ccf014461bbc6a4d60634a280b154c5f4aa/results/r2/r2c/plan.json)

| Pair | Init / reset / online seed suffixes (add 2031300000) | Execution order | One verified host |
|---|---|---|---|
| 1 | 1 / 101 / 201 | PPO → SAC | Serial slot 1 |
| 2 | 2 / 102 / 202 | SAC → PPO | Serial slot 2 |
| 3 | 1 / 102 / 203 | SAC → PPO | Serial slot 3 |
| 4 | 2 / 101 / 204 | PPO → SAC | Serial slot 4 |

Use the same backend for the four serial pairs. On two independently qualified machines, assign pairs 1+2 to A and 3+4 to B. Each machine then has both init levels, both reset levels and both arm orders. Machine and init×reset interaction remain confounded. A four-machine split of one pair per machine confounds each cell with its device. It would need additional replication or a justified timing decision. A CPU and integrated GPU on one M1 do not supply two independent slots.

Historical M3 aggregate rates were 2,297.48 PPO and 279.60 SAC training transitions/s. The R2c design estimated 6,573 s serial training from M3, or 10,053 s at its instrumented SAC rate. The following projection uses the fresh R6 measurements. PPO scales by 100 because both smoke cells reached the native maximum Adam work. SAC scales by 409,088/3,584 updates per long arm, accounting for the one-time warm-up. For evaluation, each algorithm has at most 704,000 steps. We charge five smoke cell setup/serialization residuals per long cell for the five checkpoints, then apply a 50% planning margin to the resulting subtotal. This is an assumption about future overhead, and the margin is a planning allowance, not a statistical interval. [Projection code](project_r2c.py)

| All four serial pairs | Training s | Eval s at smoke lengths / maximum steps | Setup and checkpoint allowance s | Subtotal h, max-step evaluation | With 50% margin |
|---|---:|---:|---:|---:|---:|
| M1 CPU | 7,277 | 85 / 312 | 21 | 2.11 | **3.17 h** |
| M1 MPS | 55,576 | 941 / 3,497 | 34 | 16.42 | **24.63 h** |

The proposed 21,600 s (6 h) aggregate worker and calendar ceiling accommodates the CPU estimate with margin. MPS exceeds it even at the subtotal. For release, book at least the CPU planning window on AC, check ≥2 GiB RAM and disk per worker, rerun the occupancy and namespace checks, and confirm the deadline and cumulative worker limits before opening a cell. R2c owns the separate registration and fresh populations. Keep paired arms together and hold release if the window is unavailable. Only this local CPU has both an eligible projection and measured capacity.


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

From either named clean R5 checkout use `PYTHONPATH="$PWD/src" python "$R6/results/r6_compute/check_r5.py"`. The three additional tests run on the release checkout with `PYTHONPATH="$PWD/src" python -m pytest -q tests/test_r5_portable.py tests/test_r5_readback.py`. From the R6 worktree the read-only command `python results/r6_compute/supervise.py --check` reports eligibility. The v1 seal is recorded with its failure receipt and v2 is consumed successfully. To verify all fresh evidence offline from a clean checkout of this QA branch, run `python results/r6_compute/verify_published.py`. It authenticates the 1,056,846-byte bundle, extracts into a temporary directory and checks native tensors, Adam counters, seeds, ledgers, numerical comparisons and cumulative accounting without training. Bundle SHA-256 is `59b646b65ff991bacd3df784c6f5b21169247faa40bee0f8aadcf65353bed0cc`.

**Owner checklist disposition.** Record integrated clean-clone QA, R5 inventory, local CPU/MPS inference and the separately registered throughput replacement as verified. Carry forward the consumed v1 failure and both clocks. Keep full Windows 11 re-execution, other physical hosts and full stochastic learning replication open. R2c remains a design pending owner release.
