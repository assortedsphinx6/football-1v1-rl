# D1 final diagnostic decision

**Lowering initial SAC temperature failed the registered three-pair early-learning criterion.** The early diagnostic prevention AUC gains were +8.75, +2.75 and −4.00 percentage points, averaging **+2.50 pp**. The criterion required all three gains to be positive and their mean to reach +5.00 pp. Seed 103 needed +3.50 pp. The registered seed 103 recovery completed once and both arms passed their scheduled terminal isolation checks. [Primary calculations](primary.csv) · [Sealed supervisor receipt](complete.json)

| Policy seed | Control early AUC | Low-temperature early AUC | Paired gain | Final diagnostic prevention, control / low |
|---|---:|---:|---:|---:|
| 101 | 16.25 | 25.00 | +8.75 pp | 40% / 40% |
| 102 | 19.25 | 22.00 | +2.75 pp | 41% / 41% |
| 103 | 19.00 | 15.00 | −4.00 pp | 23% / 36% |

Each checkpoint used the same 100 diagnostic starts. For seed 103 the control curve was 23, 18, 17, 32, 23%. The low-temperature curve was 23, 10, 17, 24, 36%. Its early decline was 13 pp versus 6 pp for control. At the terminal checkpoint the intervention prevented goals on 30 starts the control conceded and conceded on 17 starts the control defended. The terminal improvement occurred after the registered early AUC window. This decision describes the three registered optimizer seeds on the shared diagnostic population. [Diagnostic trajectories](diagnostic_trajectories.csv) · [Matched outcomes](diagnostic_discordances.csv)

![Diagnostic prevention trajectories for all three pairs](diagnostic_prevention.png)

## Entropy pressure, pursuit and interception

During the first 9,728 post-warm-up updates, the control exceeded the illustrative α × entropy reference on every update for every seed. Lower initial temperature reduced measured early entropy pressure in all three pairs. Physical pursuit varied by seed. The table uses mean incoming pre-release keeper velocity toward the ball. Negative values indicate retreat. [Mechanism summary](mechanism_summary.csv) · [Phase-specific losses and targets](phase_objectives.csv)

| Seed | Mean α × entropy, control / low | Low updates above reference | Approach speed, control / low (m/s) | Pre-release rows ≥1 m/s, control / low |
|---|---:|---:|---:|---:|
| 101 | 0.4367 / 0.00166 | 262 / 9,728 | −0.222 / +0.413 | 2.6% / 26.1% |
| 102 | 0.4370 / 0.00219 | 550 / 9,728 | −0.217 / −0.328 | 3.4% / 0.6% |
| 103 | 0.4375 / 0.00096 | 378 / 9,728 | −0.276 / −0.267 | 2.2% / 7.1% |

The reference is (1 − 0.99)/0.99. It assumes constant entropy and a terminal reward of +1. The figure shows realized keeper displacement toward the ball per elapsed second, averaged within pre-release intervals in 512-transition windows. The two pursuit measurements use different timing within a step. Policy actions and visited states change downstream of temperature, so these observations leave causal mediation unresolved. [Windowed physical and entropy measurements](timeline.csv) · [Incoming velocity and retreat](pursuit.csv)

![Early entropy and realized approach for each optimizer seed](entropy_pursuit.png)

Two of six cells intercepted during training. Each intercepted once. The first and second training interceptions in the remaining four cells were right-censored at 40,960. Second interceptions were also censored in both discovery cells. [Training discoveries](discovery.csv) · [Replay occupancy, exposure and age](replay_exposure.csv) · [Fixed-ID retention](diagnostic_retention.csv)

| Discovery cell | Training step | Trajectory rows | Terminal / earlier replay uses after discovery | Diagnostic interception follow-up |
|---|---:|---:|---:|---|
| 101 low temperature | 8,664 | 48 | 96 / 4,636 | One ID at 10,240, absent at the next three checkpoints |
| 103 control | 39,085 | 56 | 2 / 153 | One ID at 40,960, with no later checkpoint |

Earlier rows from these trajectories were sampled 11 and 3 additional times, respectively, before their interception occurred. Seed 102 recorded zero interceptions in both arms during training and across all five deterministic checkpoints. Seed 103 low temperature also recorded zero in both settings. Training trajectories and diagnostic IDs come from separate populations. The late control discovery has limited replay follow-up, and its terminal appearance gives no estimate of subsequent retention.

## Execution and operational accounting

The owner released one invocation with seed 103, reset stream 39103, target entropy −2 and the original automatic-temperature SAC recipe in both arms. Preflight matched the prior 83 raw files, 29 published evidence files, source seal and pinned Python 3.11.4 runtime. The current C3 allocation [950050000,950050032) was disjoint. The exclusive recovery directory was absent and preflight found no competing empirical worker. macOS submitted `org.footballrl.d1-seed103-recovery-v1` once, supervisor PID/PGID 15201, parent PID 1. Worker PIDs were 15205 and 15467. Launchd recorded one run and exit code 0. [Preflight](preflight.json) · [Job identity](identity.json) · [Arm identities](processes.jsonl) · [OS exit readback](exit_readback.json)

| Recovery consumption | Control | Low temperature | Pair |
|---|---:|---:|---:|
| Training transitions | 40,960 | 40,960 | 81,920 |
| Matched warm-up transitions | 512 | 512 | 1,024 |
| Native updates per optimizer | 40,448 | 40,448 | 80,896 |
| Diagnostic encounters / steps | 500 / 22,389 | 500 / 22,497 | 1,000 / 44,886 |
| Fresh encounters / steps | 100 / 4,210 | 100 / 4,273 | 200 / 8,483 |

Both initialization files had SHA-256 `2c2c6eb178ac249ed03dce7dbb10d9ee70e4852584e957e920136a447ddce521`. The first 512 replay insertions matched byte-for-byte, SHA-256 `14c911b0e947d93acf388bf44c701dec9259300a09574cc5815d09e5a48c4078`. Each arm's three native Adam counters matched the expected update count at all five checkpoints. Offline readback verified ten recovery snapshot identities, optimizer states and replay digests. Both native workers returned after the live-state comparison at the terminal checkpoint. There were 5,177,344 actual sampled minibatch rows across the recovery. [Barriers](barriers.jsonl) · [All snapshot checks](snapshots.csv) · [Accounting](accounting.json)

The recovery elapsed time was **1,271.344 s**. Charging the original interrupted invocation 2,160 s brings the cumulative charge to **3,431.344 of 5,400 s**. Recorded child CPU time was 841.862 user seconds and 191.857 system seconds. Across 249 monitor samples the peak summed RSS was 1,092,704 KiB, peak summed CPU was 86.0%, and minimum free storage was 51,937,062,912 bytes. The final recovery tree contains 72 files totaling 525,648,966 bytes. CPU and memory peaks are sampled, and summed RSS can include shared pages. Exact original elapsed time and the original worker's exit signal remain unknown. [Resource series](resource_samples.csv) · [Raw inventory](recovery_inventory.csv)

Across the two invocations, the exact training total is 245,760 transitions and 242,688 updates per optimizer. All 3,000 diagnostic encounters completed in 133,995 transitions. Five documented fresh ledgers account for 500 encounters and 20,968 transitions. Charging seed 102 low temperature another 100 encounters and 16,000 transitions gives a lifetime fresh debit of 600 encounters / 36,968 transitions and a combined evaluation debit of **170,963 transitions**. The documented combined evaluation total is 154,963 transitions. The original seed 102 low-temperature final fresh ledger and live-state isolation remain unresolved. Fresh outcome labels remain sealed. The original invocation retains its interrupted receipt. [Evaluation debits](evaluation_debits.csv) · [Original stopped receipt](../d1_scientific/interruption_receipt.json)

## Provenance and review

| Item | Commit or SHA-256 |
|---|---|
| Frozen scientific baseline | `27527610ce9f31cf62d5ba95ccd2f526e74a1114` |
| Accepted interrupted evidence | `117944037def58215fe229d0b724fb2c1f6037dc` |
| Approved recovery source | `14e27e781a409919ddeffad32434b2fb7802fbe8` |
| Recovery registration | `dd7ea422ab2f40080fb938a66e26c64db172a6fbb3d16ed5ef7d6c61993c64bf` |
| Native registration | `1827824593021abfd1ea7c1cb87d7aa96897207869308a961a7a43e85794db85` |
| Results and figures commit | `e716b953e9ba555ff0852b229a7b5944a0a6f10b` |
| Published evidence hash index | `7bbcc6f781a6b389dbd93a520f4e779ccbd75c867c786771588fd7c1868c9a08` |
| Recovery completion receipt | `971ebfca73089d2038f05616296ec51df02aed2f56667e20e8b6bd5238fa7b47` |
| Recovery per-arm manifest | `30e02cd97fd50d9999c9e3dd2fcb68d02a89f57b1e490a17aaaaee345c78af0b` |
| Full recovery inventory | `7161c666e3e7c28ca7ea6235dbf0813a89b46f485fad8c0e239dc3ccca2eb5b8` |
| Original 83-file manifest | `f9617ea606d61f1838de3157aa629b0c4586162b969cb9b3953b4becb5bb27c6` |

The post-run custody check matched the accepted original evidence again. Raw snapshots, minibatches and opaque fresh ledgers remain in the two local artifact namespaces. The registered execution command is preserved with the authorized source. The published evidence index covers the result tables, receipts, readback instructions and both figures. [Registered command](../d1_recovery/HANDOFF.md) · [Readback instructions](READBACK.md) · [Evidence hashes](evidence.sha256)

**Coordinator 03 review requested.** Suggested owner checklist entry: “D1 three-pair diagnostic decision reconciled; registered early rescue criterion failed (+2.50 pp mean). Seed 102 terminal fresh ledger and final isolation unresolved. Fresh scientific review deferred.”
