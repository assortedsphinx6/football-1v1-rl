# D1 recovery registration · seed 103 only

**Release decision requested.** Approve one recovery invocation for the missing prespecified pair, including both terminal fresh evaluations. Charge 2,160 seconds to the interrupted invocation and cap this job at 3,240 seconds. The combined allocation stays at 5,400 seconds. Preparation consumed zero scientific scenarios and zero optimizer updates.

## What stopped and what survived

The accepted raw manifest matched all 83 paths, lengths and SHA-256 digests (1,049,641,795 bytes). All 29 published files in d1_scientific, including the stopped receipt, resource series and analyses, matched the accepted Git tree. Hashing read opaque bytes. Original fresh outcome summaries stayed sealed. The 102 low-temperature terminal fresh ledger and post-evaluation live-state isolation remain unresolved. [Custody and clock evidence](custody.json) · [Original interruption receipt](../d1_scientific/interruption_receipt.json)

On December 5 CST, the resource file was created at 22:01:34.305 before the wrapper started its monotonic timer. The Codex desktop log recorded a macOS system shutdown request at 22:36:37.791. The last monitor sample at 22:36:38 reported **2,104.341 s**. The terminal diagnostic ledger was written at 22:36:54. System shutdown history records shutdown at 22:36 and reboot at 22:37. The new kernel's boot timestamp was **22:37:18.698**. Processes from the old boot could not survive that boundary. File creation to next boot spans **2,144.393 s** on the host clock. The upper charge of 2,160 s rounds outward and covers the observed difference between file timestamps and the monitor clock. Runtime is bounded, with no exact final reading. The logs establish host shutdown during execution. The shutdown initiator, individual worker exit time, signal and exit code remain unknown.

Evidence sources were the published resource wrapper and monitor series, APFS creation/modification timestamps, the local Codex shutdown log, macOS shutdown/reboot history and the kernel boot timestamp. The old 5,400-second alarm never supplied a timeout receipt. The lower bound of 2,104.341 s alone would overstate the recoverable allowance.

## Fixed population and allocation

| Item | Each arm | Recovery pair |
|---|---:|---:|
| Policy seed / reset stream | 103 / 39103 | matched |
| Initial-temperature arms | auto or auto_0.01 | automatic target −2 in both |
| Training transitions | 40,960 | 81,920 |
| Uniform warm-up transitions | 512 | 1,024 |
| Native updates per optimizer | 40,448 | 80,896 |
| Diagnostics at 0, 10,240, 20,480, 30,720, 40,960 | 500 encounters | 1,000 / ≤160,000 transitions |
| Fresh at 40,960 | 100 encounters | 200 / ≤32,000 transitions |

Training uses the original [960000000,970000000) reset namespace, diagnostics [950020000,950020100), and fresh [950021000,950021100). The control and intervention share their registered initialization witnesses, 512-row warm-up prefix and single-active-worker schedule. The original accepted authorizations cover the old data only. The proposed release includes both new terminal fresh evaluations because the native cell invokes them automatically. Any future access to the 102 missing ledger is outside this registration.

Debit the uncertain 102 evaluation at its full upper bound of **100 fresh encounters / 16,000 transitions**. Adding recovery to the documented original consumption gives 245,760 total training transitions, 3,000 diagnostic encounters and 500 documented fresh encounters if recovery succeeds. Including uncertainty, lifetime fresh debit is at most 600 encounters and combined evaluation debit is at most 3,600 encounters / 309,594 transitions using the measured original counts. The registered evaluation ceiling is 576,000 transitions. No substitution, extension or retry is registered.

## Implementation and operating boundaries

The submitted process verifies the accepted evidence, original runtime and both registrations, checks the new root is unused, checks free storage and scans for conflicting native D1 workers. A release creates exactly one exclusive local tree at `artifacts/d1-seed103-recovery-v1/`. It submits a one-shot macOS user LaunchAgent in the GUI login domain, with a fixed label, immutable start/deadline record, persistent stdout/stderr and one active compute thread. The plist lives inside the recovery tree. RunAtLoad launches once at bootstrap. KeepAlive is disabled and the plist is outside login startup directories. macOS Desktop access for the pinned Python interpreter was exercised in synthetic validation.

The OS owns the supervisor. Separate records identify its PID, process group, parent and boot, and both arm worker PIDs and commands. Both workers and all native snapshot evaluators inherit the supervisor's isolated process group. A worker must receive its original initialized and warm-up barrier releases in order. The supervisor checks identity and prefix bytes before releasing further work. Waiting on one worker leaves the peer blocked. Data generation runs on one CPU thread with caps on Torch and numerical libraries. Idle processes can coexist.

The adapter calls the authenticated original `cell(config,103,39103,arm)`. Its module globals redirect the output root and evaluator subprocess entry point, and wrap the native environment's reset and step calls with debit recording. The child entry validates the new path, arm, snapshot hash, checkpoint and bank, then calls the original `evaluate` function. No training, optimizer, replay sampling, evaluation loop, loss or environment source was edited. Completed native cell return witnesses final live-state isolation. The new adapter journals add I/O overhead, which remains unmeasured at scientific scale. [Restricted worker](worker.py) · [Native code](../gate_d1/run.py)

Each arm has a training journal and one journal per checkpoint/bank. Single-writer intent and completion bytes distinguish reset, step and terminal. On successful return, exact counts must reconcile against the native insertions, minibatch/update witness lengths and all six evaluation ledgers per arm. Each original update already validates all three native Adam counters. A hard interruption can leave one unmatched operation intent in the active stage. Preserve that uncertainty and any partial native update witness. An abrupt host or storage loss can also leave incomplete on-disk writes. Samples and raw files remain available for forensic accounting.

The monotonic clock starts **before OS submission**, after read-only preflight. Stop scientific work five seconds before the 3,240-second deadline to allow shutdown. An interval timer and polling watchdog cover blocking stages. Collect storage, per-process RSS/CPU and per-arm debit samples at approximately five-second intervals while workers run. Require ≥2 GiB free at entry, ≥1 GiB sampled free during execution and ≤1 GiB sampled recovery payload. Stop on identity, resource, census, barrier, isolation, deadline or child failure. Terminate the job group, escalate lingering members, and persist exit codes and partial debits. Launchd also cleans up surviving members on supervisor loss. A later status query records an abnormal launchd exit or changed boot as a postmortem failure with unknown exact elapsed time. A host reboot ends the job and leaves its exclusive artifacts for review. The supervisor does not resubmit it. [Supervisor](supervise.py) · [Custody and reconciliation code](evidence.py)

## Decision after an approved recovery

Only after both cells return successfully, validate all snapshot identities and evaluation censuses. Recompute the seed-103 diagnostic AUC using the native `early` function at the original three checkpoints. Combine its intervention-minus-control gain with +8.75 and +2.75 pp. Consistent rescue requires three strictly positive gains and a mean ≥5 pp. Arithmetic therefore requires seed 103 to reach **+3.50 pp**. Report the decision for every outcome. The threshold changes no allocation or setting. Counting fresh encounter IDs and durations verifies operational debits. Fresh scientific assessment stays incomplete across the six cells. No six-cell fresh estimate or retroactive passing receipt for the original run is produced.

The synthetic validation uses byte fixtures, copied return values, mock workers and actual OS process lifecycle checks. It establishes routing, barriers, accounting, timeout handling, descendant cleanup and exit receipts. It does not establish recovery throughput or scientific performance. [Synthetic source](synthetic.py) · [Validation receipt](validation.json)
