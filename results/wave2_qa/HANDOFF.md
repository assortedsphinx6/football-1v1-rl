# Second-wave local execution queue

R6 owns resource scheduling on the shared Apple M1. R7 owns scientific reservations. The common directory is `~/Desktop/1V1 Football/coordination/wave2/`, outside all tracked source trees. The scientific and resource receipts have separate authors and digests. Only R7's `reservations/<job>.registered.json` with status `registered`, schema `football-wave2-reservation/v1`, and an independently supplied SHA-256 can support a grant. Namespace holds cannot enter. R7 confirmed this division and the registration schema. R4 requested first position for its panels (1,600 resets, 256,000 maximum transitions, 900 combined worker seconds); status is pending R7 registration and mechanical parity. These bounds describe one combined envelope, not 900 seconds separately for each constituent panel. The directory stays local. The source and instructions here can be published without transferring the private custody archive.

## Capacity

The shorter-wave clock opened at **17:27:19.209632 CST on Sunday, December 6, 2026**. The owner set the cutoff at **23:59:00 CST**, giving 23,500.790368 calendar seconds at opening. The shared numerical budget is 10,800 worker-seconds. At each claim the scheduler records the current remaining calendar and worker seconds and requires the full individual cap to fit both. All successful, stopped and failed starts are charged. Startup, computation and foreground readback are inside the slot. Static review is independent of this budget. R2c and the longer SAC intervention have no release under this window.

The M1 has eight cores and 16 GiB unified RAM. The first inventory found AC power, 3,940,712,448 available RAM bytes, 36,829,818,880 free disk bytes and no competing project Python processes. Three retained historical launchd services (D1 recovery, C3 and demo-initialized SAC) and the R2a service were loaded and idle. Inspection used `launchctl list` only. The seven active checkout paths remain in place. Consolidation receipt `6809ee15160a267d5cf704f388ce0bd8909280c5` matched the local closure file byte for byte.

## Operator interface

Use R6's pinned Python 3.11 environment at `artifacts/r6-preflight/clean-main/.venv/bin/python` from the active R6 worktree. Invoke `results/wave2_qa/schedule.py inspect` for read-only capacity and `status` for JSON event history. R6 alone writes scheduling grants and windows. Package owners retain study registration, native worker limits, checkpointing and saved readback. Registered commands must be single foreground Python CPU drivers on an active package checkout, with no detached, launchd or independent numerical descendants.

R6 reviews the immutable scientific receipt, worker, owner release, allocations, clocks and output custody before appending a grant. `grant PATH` accepts the reviewed job, checkout commit, tracked runner, argv, registration path, sealed project file digests, R7 reservation filename and digest, full reviewed reservation, worker cap, foreground CPU contract and owner release reference. A grant becomes eligible for `run JOB` only within its own window. Static preparation must never issue itself a scientific release.

Each queue event is a separately fsynced JSON file published with an exclusive hard link. The permanent advisory mutex serializes event allocation and eligibility checks. Consecutive sequence numbers and previous-event SHA-256 links detect gaps and altered predecessors. An acquire event is the durable exclusive lock across both lanes. A worker must validate its parent PID and creation time, its new process group, the unique live claim, resource state and scientific input bytes before importing the driver. The supervisor sets one numerical thread and enforces wall and resource floors. It records release only after the child exits and its process group is empty. A missing release survives process death and blocks every subsequent worker. Inspect the process identities, group, journal, artifacts and actual debit before a separately recorded manual reconciliation. No PID disappearance, timeout or stale file silently requeues a study.

Dispatch in order among scientifically ready candidates. The registered baseline order is R4 crossing then causal/oracle, R2 stochastic prefit then demonstration PPO, R5 controlled offline, R3 strategy and shared SAC/IQL ranking when its common interface is available. Held dependencies leave independent eligible work free to proceed. R6 cannot use a second chat, Metal, or hosted hardware as another slot.

## Protected R2c queue entry

`python results/wave2_qa/schedule.py run r2c` is the held dispatch. The machine-readable [four-block schedule](r2c.json) carries the original source, seeds, pair order, checkpoints, budget and relative offsets. One foreground allocation spans all four pairs on CPU. Existing source `9cb45cc` contains a design and plan generator. The scientific worker and its reservation must be pinned separately before dispatch; the plan generator does not train. The owner must release a protected window specifically for R2c. Each block has a planning allowance of about 2,854 seconds. Eight cells × 409,600 steps plus 8,800 evaluations × 160 maximum steps give a ceiling of 4,684,800 simulator transitions. The registered cumulative and calendar ceilings are each 21,600 seconds. The measured CPU projection with 50% allowance is 11,414.6 seconds, or about 4.15 hours in the slower instrumented sensitivity. Do not shorten cells, drop pairs or change evaluation exposure to fit the short lane.

## Final comparative benchmark capacity

At the four-pair R2c scale, budget 3.17 CPU hours for each environment version's PPO/SAC block. Fresh matched V1 controls and V2 adaptation at that scale need about 6.34 hours total before offline data and fits, with a slower sensitivity of 8.30 hours. These are capacity estimates for original mechanics. V2 reset cost, trajectory lengths, observations and driver overhead need independent accounting. One eligible CPU slot exists.

The authenticated 12 R5a fits over two nested populations took 309.78 seconds together. One 5,000-update BC fit took 13.37–16.33 seconds, IQL 31.99–42.83 seconds. For three seeds × both methods at one pool size, reserve roughly 178 seconds per version at the observed upper per-method times, plus dataset production, evaluation, diagnostics and serialization. R5a measured 13.50 seconds for collection and 23.26 seconds for assessment at its own allocation. Each fit drew 640,000 rows. V2 needs version-specific dataset identity and transition semantics. Use the same saved data across matched objectives only when the variant and collection contract support it.

For each version preserve the observation/action/reward/hook hashes, complete registration and seed roles, initial tensors, paired split/physical starts, native checkpoints including all optimizer/target states, actual submitted actions, training/reset and terminal ledgers, update rows, diagnostic/final assessment ledgers, serialized comparison script, failure receipts and both wall clocks. Match V1 controls on algorithm, initialization, reset/online RNGs, training budget, endpoint, data split, objective, evaluation population and intervention assignment. Historical M3 endpoints used 204,800 interactions; R6 smokes used 4,096. Neither is the proposed matched long control. Exact R2c controls could be reused only if the eventual V1 design adopts its full contract. Loading a V1 model on V2 estimates transfer; fresh V2 fitting estimates adaptation. Retain both as distinct comparisons.

## Independent QA at startup

At pinned integrated main `73c4455` the continuation index verified 365 hash references across ten records. The separate historical verifier also passed, including 137 hybrid archive members. The historical stopped R2a record and failed R6 v1 remain alongside their reconciliations. R7's 49 bounded protocol and variant tests passed, including manufactured baseline/hook parity and interrupted receipt handling. No historical scientific experiment was rerun.

From pinned R5a `fe0be03` the independent [reader](baseline.py) matched 49 private artifact hashes locally, verified native optimizer counters in 12 checkpoints, checked both dataset manifest identities, and reconciled 3,600 paired encounters with 151,498 steps. All four historical fitting interaction guards reported zero. Recomputed prevention interactions by seed were −0.5, −3, +13 pp IID and −1, −1, +7 pp adaptive. Seed SDs matched the publication. These are checks on the completed first wave. [Compact receipt](baseline.json)

R7's immutable record binds the active workspace-relative checkout (including its dedicated wave-two worktree), full source commit, config/allowlist/runner/registration digests, named checkpoints, role-indexed physical and RNG domains, pairing, action and shot stream assignments, per-cell counter maxima, thread/RAM/disk/seconds limits and a fresh receipt destination. R6 compares the complete reviewed record at grant and worker entry. A separate real foreground-process fixture verified native Torch thread counts, successful exit accounting and double-launch rejection in an isolated temporary Git repository. Zero scientific work was performed in this fixture.

## Allocations after R7 coordination

| Foreground job | Seconds | Checkout | Release dependency |
| --- | ---: | --- | --- |
| r4-cross (includes oracle) | 900 | R4 wave2 | mechanical parity and R7 seal |
| r2-prefit | 420 | R2 wave2 | native release and R7 seal |
| r2-ppo | 1,100 | R2 wave2 | registered demonstration initialization |
| r5-offline | 3,000 | R5 wave2 | authenticated R5a data and native parity |
| r3-strategy | 600 | canonical R3 | three stages under one claim |
| joint-ranking | 760 | R2 wave2 | shared prefix interface |
| r5-ranking | 600 | R5 wave2 | independently verified offline and shared-prefix evidence |

The seven requested caps sum to 7,380 s, leaving 3,420 s unassigned. R5's two grants share its original 3,600-second ceiling. The separate ranking cell can spend at most 64 prefix replays, 20,480 prefix steps, 512 restores and 81,920 suffix steps. Its reservation must bind the exact 64-prefix manifest and parent reservation. An unsealed hold supplies no permission to replay a prefix.

R6's operator uses `admit.py` to bind the independently received R7 SHA-256, pinned commit, native runner, exact native arguments, owner release and cap. Named checkpoint digests require local custody verification. The scheduler records a missing native receipt as an unsuccessful exit even when the process returns zero. A process release alone does not certify a scientific result.

R2's long-lane checkout is `football-1v1-rl-r2-wave2`. The R2c driver is `results/r2_wave2/long/runner.py` with argv `["--protected-window"]`. It validates its own input seal and requires the same process identity in the R6 long-lane journal before any empirical work. The longer SAC intervention has a distinct planning-only entry with no numerical budget or launch window.
