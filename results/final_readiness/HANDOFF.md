# F1B R6 · Device readiness and independent QA

**Disposition.** One M1 CPU runtime has a measured inventory. Host B has no inventory, parity receipt, measured rate or transfer consent. Eight saved native adapter attempts passed independent readback. Six completed and two failed as recorded. F1B consumed **zero pilot or scientific worker seconds, resets, transitions, fits and assessments**. The two-device pilot and final block placement await separate decisions.

Branch `f1b-r6-final-readiness` starts at the common F1A contract `869b892b5d899cfd1c017a08e38fdb2bc75be09c`. The QA implementation and eight-case catalogue are pinned at `a4d4b7f567141e45d3a0a5bd92a3f5430eb9289e`. R7 joined these native readers with all four adapters at `f315a946a2c4420d545b60ec104a2b08eb092757` and reported 180 passing joined tests. The branch tip adds the host enrollment checks, release envelope and capacity calculation. All F1B-R6 tracked changes are under this directory.

## What is physically available

| M1 snapshot, December 6 at 21:12:33 CST | Result |
|---|---|
| Hardware and OS | Apple M1, 8 physical and logical CPUs, 16 GiB unified memory, macOS 26.3 arm64. CPU and MPS available. CUDA unavailable. |
| Power and resources | AC confirmed. 3,279,568,896 B available RAM, only 55.6 MiB over the 3 GiB floor. 35,078,692,864 B free disk (32.67 GiB). |
| Contention | Zero other Python processes at inspection. Four loaded historical services had no PID. The retained scheduler chain had 63 events and zero unreleased claims. |
| Runtime | CPython 3.11.4, PyTorch 2.9.1, NumPy 2.2.6, Gymnasium 1.2.2, SB3 2.7.1, setuptools 80.9.0, psutil 7.2.2. One Torch intra-op and inter-op thread. Accelerate backend, deterministic-algorithms flag false. |
| Local custody | All twelve historical actor byte digests and frozen M4 dataset checked. Dataset SHA-256 `9cc8b63ce4f3c3d18c28657a900903686f75482de556b328b7c732816217eae2`. The four final scientific views still need fresh authorized collection and coverage. |
| Prior clocks | 1,384.793671 s in the short lane and 3,257.082622 s in the protected SAC lane, already consumed. These are historical debits. |

The hardware observation is past its entry validity interval. Obtain a new review inside the protected window. CPU and MPS share this machine and its memory. Historical M1 short-run CPU PPO/SAC rates were 2,123.91/287.45 training steps/s. MPS reached 158.24/41.35 on that small workload. Protected ordinary CPU SAC reached 203.1 steps/s. Only the last rate is used directly for V1 SAC planning. Package RECORD digests, executable and native-extension digests, Torch build configuration, disk, power and service observations are available for comparison. [Hardware receipt](host-a.json) · [Independent resource readback](host-a-readback.json) · [Historical custody](custody.json) · [Historical hardware pilot](../r6_compute/HANDOFF.md)

### Minimal teammate action

On the teammate’s physical machine, use its project Python 3.11 environment and the published R6 commit from this handoff. From the checkout root run this once, writing to a new local filename. The same command works in PowerShell and a POSIX shell.

```sh
python -B results/final_readiness/inventory.py --host B --output host-b.json
```

Return the inventory metadata if the teammate consents. This step reads local metadata and writes one file. Private checkpoint, demonstration and ledger transfer would require separate consent for the specific files and recipient. Before placement, authenticate the inventory and source/runtime pins, identify the physical worker and any competing processes, repeat the fixed public loader/action probes on that device, record numerical differences under the registered comparison, and confirm the host can meet the live AC, RAM, disk and thread gates. Unknown sensor values require local verification. The present worker implementation requires positive AC telemetry at entry. GPU availability alone provides no second-device throughput estimate. [Portable probe](inventory.py)

## Custody, grants and the proposed pilot

R7 alone issues the immutable scientific registration. R6 compares its independently supplied raw SHA-256, historical exclusions, physical/rng allocations, cells, inputs and exact prospective schedule. The local audit consolidated 53 historical exclusion ranges. R7 separately checked all 96 proposed spans against 44 indexed or retained sources, with zero intersections. That check created no hold. Recheck the current registry immediately before issuance. The pilot has no production ranges, worker grant or populated release. [Pilot namespaces](pilot-proposal.json) · [Local exclusion receipt](exclusions.json) · [Prospective release and envelope](pilot-envelope.json)

The A/B physical bases are 2,130,000,000 and 2,130,100,000. Each host has disjoint PPO, SAC, IID and held-out ranges plus 44 scoped RNG ranges. The PCG64 reset-order seed independently permutes each parity, then interleaves the two lists. Each matched version can consume the first 2,049 starts per algorithm, including an automatic reset. The projection includes all domain digests and inference starts. Its canonical SHA-256 is `3e56edd0d04b5d5abab20df39ca9354749029db034be70993b6477fc388a7155` on A and `95ed323040a5ea9b966b99190e79fefbe06693e07831e606c4d5828f60390138` on B. [Schedule projection](pilot.py)

| Prospective pilot unit | Per host | Two hosts |
|---|---:|---:|
| PPO/SAC × V1/V2 training | 4 × 2,048 transitions | 16,384 transitions |
| Training reset attempts | 8,196 | 16,392 |
| Supervised / offline minibatches | 32 / 32 at 128 rows | 64 / 64 |
| Assessment | 16 per opponent/version, 96 total | 192 |
| Assessment transition cap | 15,360 | 30,720 |
| Combined simulator transition cap | 23,552 | 47,104 |
| External time and artifacts | 900 s, 1 GiB | 1,800 worker-s, 2 GiB |
| Worker, floor, retries | One CPU worker, one thread, 3 GiB available RAM, 8 GiB free disk, zero retries | Independently gated per physical host |

R6's single coordinator opens a locally provisioned SQLite database with an independently known identity. A transaction mirrors one issued allocation and rejects any previously covered interval, including spent issues on either host. A direct owner release separately binds the issue, host, registry, enrolled host directory, host binding, live review and external time window. Grant creation and host occupancy share one immediate transaction. Only the registered worker receives the out-of-band grant pin. On the physical host it checks the signed-off directory and the registry-scoped machine identity, creates the exclusive directory atomically, writes the PID/creation-time identity and permanent spent receipt, and checks the live resource and thread gates. Local exit archives the lock. Central release requires the original grant, independent process-group termination evidence and an elapsed-time debit, including on failure. Uncertain state stays occupied. A disconnected host, cloned registry or chat message cannot grant a second attempt. The trust boundary is one R6-controlled authoritative machine and one enrolled local custodian per physical device. The SHA pins require independent authenticated delivery. [Registry and worker entry](claims.py)

The proposed envelope has fourteen cells per host across training, offline and assessment stages. Pause at each dependency. A real supervisor must check aggregate new bytes, wall time, per-call counts, power and memory throughout the run and terminate on a failed gate. Before release, join and test the compact-dose native invocation and external watchdog end to end. The published learner adapters and eight accepted fixtures exercise final or manufactured doses. Passing them does not demonstrate that a 32-minibatch pilot will fit or stop at its own limits. Pilot-ready frozen inputs, source registration, direct release and fresh runtime reviews are outstanding. A full final fit must never be used as a readiness probe.

## Independent saved-evidence readback

R6 also reviewed R7's joined source in a separate clean local clone. It authenticated the unchanged F1A blobs, the explicit changes to lifecycle, assessment and contract navigation, and the full joined scientific source diff. The original F1A plan and historical hardware receipt retain their exact bytes. An unchanged-science descendant passed with its actual HEAD recorded. Five malformed or changed-source cases failed, including an untracked scientific module and a subsequently committed change. The joined resource readback records the original snapshot and all release blockers. [Joined resource review](joined-source-readback.json) · [Exact joined plan](joined-host-a-plan.json)

The registration pins prospective input bytes first. The supervisor subsequently binds claim, release, runtime and host, and finally pins receipt, raw usage, factory journal and native output inventory. The independent reader reconstructs actual work from original R7 begin/completed pairs. R3 assignment/reset/terminal events identify physical starts, latent seals, shot and policy keys, partial episodes and pending resets. R2 native SB3 ZIPs bind actual update clocks and training dose. The reader checks raw pre-treatment tensors, optimizer state, protected parameter roles and the separate supervised Adam. R5's reader reconstructs expanded training rows, regenerated sampled-index streams and seed-initialized model role hashes, then checks endpoint tensors and all named native optimizer clocks. Offline fit simulator counts must be zero. File byte totals include externally located R2 event files. Manufactured timers are producer observations. Independent external wall time remains null on these fixtures.

| Saved native attempt | Independent result |
|---|---|
| R2 PPO-A | Completed 2,048 transitions. 228 reset attempts, 227 terminals, one open episode, 80 joint Adam updates. |
| R2 SAC-D | Completed 516 transitions. 58 attempts, 57 terminals, one open episode. Four actor, joint-critic and temperature updates each after warm-up, 256 replay rows, separate 2,000 prefit updates. |
| R2 mid-episode failure | Failed after 11 transitions. Two reset attempts, one terminal, one open episode. |
| R2 automatic-reset failure | Failed after nine transitions. Two reset attempts, one terminal, zero open episodes. The second attempt remains charged. |
| R5 collection, V1 and V2 | Each manufactured file contains 2,100 completed episodes and 4,900 rows. Both assignment schedules, row successors, raw member digests and terminal boundaries verified. |
| R5 BC-A and IQL-D | Each fixture consumed two native minibatches, 256 shared rows and zero simulator calls. All expected Adam clocks equal two. |
| R4 hybrid prefix reuse | Independent saved-file check of three LL/LA pairs and six native terminal records, including interception, release-contact and observed flight. The prefix bytes, terminal outcome and phase agreed with independently pinned sources. Reset and step were guarded. |

The producer catalogue pins each receipt, registration, original usage, factory journal, independent supervisor and QA artifact. It records the retained custody path relative to this checkout. The R2 source-matched producer index is `c719aa56d71a5469cdd5e9746f876a9ac3bc94f03632cb4de00e59f4da592e01`. The retained native artifacts are local. A clean clone can run the no-fit manufactured tests immediately with the pinned dependencies. Replaying the eight retained cases also requires their authenticated custody roots. [Eight-attempt catalogue](producer-readbacks.json) · [Observed resource debits and failure details](manufactured-debits.json) · [Cross-checked adapter source and test digests](adapter-pins.json) · [Native reader](native.py)

Exact identity applies to authenticated existing bytes. Numerical agreement on a second machine requires comparing outputs for the same fixed input and weights. Stochastic training reproducibility requires separately registered matched blocks, work exposure and seed-level effects. Historical V1 weights serve as frozen deployment references. The fresh A–D controls require the final recipes and coupled seed design. A change of environment, training recipe, seed block or dataset is a separate experimental condition.

## Final capacity and placement

The production budget is **32 online fits, 24 offline fits, 4,200 distinct collection episodes and 89,088 assessments**. It includes 3,276,800 online transitions, up to 672,000 collection and 14,254,080 assessment transitions. Total **18,202,880** requires both authenticated row reuse and LL prefix reuse. Loss of all reuse raises the ceiling to 19,146,240. Stop and reprice before either reuse fails. Fresh offline fits consume 15,360,000 row draws. Improved online initialization adds 4,096,000 supervised row draws. At full native dose, each SAC fit has 101,888 post-warm-up updates per optimizer and 6,520,832 shared replay-row draws. PPO permits up to 4,000 joint updates per fit, with actual exposure measured from native clocks under its KL stopping rule. Historical actors and pilot endpoints cannot replace fresh cells. [F1A design](../../configs/final_integration_v1.json)

Candidate placement keeps PPO and SAC online blocks 0/2 and BC/IQL offline blocks 0/2 on A. B receives online blocks 1/3 and offline block 1. Keep A–D and their paired deployment assessments together within an algorithm/block. Never move a partially consumed block. In this cost scenario A handles 32 fresh actors and five frozen references, B handles 24 fresh actors and twelve frozen references. Both versions and both assessment banks for a given actor stay on one verified deployment host. Host is aliased with block. Report individual block differences, host assignments and sensitivity alongside aggregates. This design cannot identify an independent hardware effect.

| Operation | Pricing basis |
|---|---|
| Collection and freeze | One host, all matched controller/version collections. 4,200 episodes at assumed 16/s plus 40 s per view for four seals and coverage. |
| Online fitting | Eight 102,400-step fits per algorithm/version. SAC V1 203.1 steps/s historical, SAC V2 assumed 150. PPO V1/V2 assumed 1,600/1,200. These rates include native online updates. Prefit priced separately at 160 minibatches/s. |
| Offline fitting | Twelve BC and twelve IQL fits, 5,000 minibatches each. Allow 18 s and 43 s per fit respectively, informed by earlier R5 fits. |
| Endpoint assessment | 74,752 encounters. Price V1's 37,376 at 50/s, V2's 18,688 static IID at 40/s and its 18,688 held-out risk forecasts at 8/s. |
| Diagnostics and hybrid | 10,240 diagnostic and 4,096 LA encounters. Half on V1 at 50/s and half on V2 static at 40/s. LL reuse requires matched raw possession bytes and terminal custody. |
| I/O, transfer, verification | Three seconds per 160 online snapshots and 24 offline endpoints for save/reload. Six seconds per 73 final reference bundles for byte/readback checks. Reserve 600 s of serial staging for a consented two-host transfer. |
| Margin | Add 50% to the resulting critical path. An equal-speed two-host scenario assumes independent host-local assessment and diagnostics once their inputs exist. |

With those assumptions a single M1-like CPU needs **7 h 03 min**, two equal-speed CPUs need **3 h 56 min**, and a half-speed second CPU needs **7 h 10 min** under the proposed split. The second device can lengthen the critical path. A drop in V2 risk throughput from 8 to 2 encounters/s adds 7,008 worker-seconds before margin. At the proposed December 7 10 AM CST cutoff, the corresponding latest starts would be approximately **02:57, 06:04 and 02:50 CST**, respectively, before allowing for a separate pilot or release delay. The cutoff and those slots remain unconfirmed. The M1 inventory at 21:12:33 CST left 12 h 47 min of calendar exposure to that proposed cutoff and zero released time. Presentation remains held. [Per-operation and per-host arithmetic](capacity.json) · [Recalculate](capacity.py)

These estimates must be replaced by actual per-host training, update, inference, persistence and transfer measurements before freezing placement. A short PPO cell covers one rollout. SAC has only 1,536 post-warm-up updates per pilot cell. Sixteen assessments per opponent/version poorly characterize tails and risk-forecast cost. Record elapsed time and steps per encounter separately for all six opponent/version cells, as well as native updates, endpoint I/O, transfer bytes, elapsed transfer time and independent verification. Retain the external clock on failure. The 8 GiB floor and 1 GiB artifact cap apply to the pilot. For production, measure bytes per step/episode including raw native logs, both sides of LL/LA evidence, checkpoint bytes, transfer staging and the verified copies, then ensure the complete peak fits each host's free disk before release.

## Verification and owner disposition

From this checkout, using the pinned environment:

```sh
PYTHONPATH=src:. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 artifacts/r6-preflight/clean-main/.venv/bin/python -B -m pytest -q -p no:cacheprovider results/final_readiness/test_resources.py tests/test_final_contract.py
PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 artifacts/r6-preflight/clean-main/.venv/bin/python -B -m results.final_readiness.check_saved
PYTHONPATH=src:. artifacts/r6-preflight/clean-main/.venv/bin/python -B -m results.final_readiness.check_join /path/to/reviewed-r7-checkout
python results/final_readiness/capacity.py
```

The first command passed 41 tests, including malformed/changed inputs, byte tampering, failed reset accounting, optimizer exposure, symlink escape, duplicate/concurrent grants, host binding, stale occupancy and aggregate pilot debit. The second reproduced all eight saved QA artifact digests without fitting or stepping. Mark local inventory, adapter readback and prospective namespace review complete. Leave teammate inventory and parity, authenticated pilot inputs, compact-dose supervisor integration, consent, measured capacity, confirmed cutoff and separate owner release open.
