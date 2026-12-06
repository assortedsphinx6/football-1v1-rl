# D1 seed 103 release decision

**Hold execution for Coordinator 03 and owner approval.** The proposed release covers one invocation of the original seed 103 pair, including both terminal fresh evaluations. Approve 81,920 training transitions, 80,896 native updates per optimizer, 1,000 diagnostic encounters (≤160,000 transitions) and 200 fresh encounters (≤32,000 transitions). Charge the uncertain seed 102 evaluation another 100 encounters and 16,000 transitions. Charge the original invocation 2,160 seconds and allow recovery 3,240 seconds, including shutdown. The accepted cumulative ceiling is 5,400 seconds.

The 83 original raw files and 29 published evidence files passed hash reconciliation. The host shutdown and next boot bracket the interrupted run. The last measurement was 2,104.341 seconds and the host-clock upper bound was 2,144.394 seconds rounded outward to the millisecond. The original invocation remains interrupted. The seed 102 intervention's final fresh ledger and final live-state isolation remain unresolved. [Custody evidence](custody.json)

The synthetic checks passed in the actual worktree. A detached mock pair completed, a warm-up mismatch halted both workers, a deadline stopped the process tree and abrupt supervisor loss produced a launchd postmortem. Production preflight verified the pinned runtime, source hashes and unused recovery namespace. Scientific throughput and the three-pair outcome remain unmeasured. [Validation receipt](validation.json) · [Exact registration and safeguards](PROTOCOL.md) · [Sealed inputs](registration.json)

Run this command **once, only after separate approval for training and both evaluation banks**, in the current macOS GUI login. The invocation returns after submitting the job.

```sh
cd '/Users/assortedsphinx/Desktop/1V1 Football/football-1v1-rl-failure-modes' &&
../football-1v1-rl/.venv/bin/python -IB results/m3_failure_modes/d1_recovery/supervise.py --release dd7ea422ab2f40080fb938a66e26c64db172a6fbb3d16ed5ef7d6c61993c64bf
```

Use the same interpreter and script with `--verify-only` for preflight, or `--status` after submission for an operational receipt. Retain the exclusive local directory `artifacts/d1-seed103-recovery-v1/` on every exit. A stopped job consumes this invocation. Any further action requires review.

After a successful recovery the supervisor combines the seed 103 diagnostic gain with +8.75 and +2.75 percentage points. The original decision requires a seed 103 gain of at least +3.50 points. The six-cell fresh assessment remains incomplete. Suggested checklist entry for the owner: “Seed 103 recovery sealed and synthetically validated; independent release pending.”
