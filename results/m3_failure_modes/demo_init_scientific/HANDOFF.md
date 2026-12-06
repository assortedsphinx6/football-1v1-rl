# Demonstration-initialized SAC passed the terminal fresh interception screen

After 102,400 online transitions per cell, demonstration initialization increased fresh pre-release interception from 34/300 to 62/300 and unconditional prevention from 172/300 to 201/300. Two of three matched pairs improved. The third pair intercepted seven fewer starts and prevented nine fewer goals per 100. All six cell reports and both terminal banks reconciled to the one-shot execution receipt. [Registered design](../demo_init_sac/PROTOCOL.md) · [Native receipt](complete.json) · [Full numerical results](NUMERICAL_RESULTS.md)

## Registered decision

Each cell evaluated the same 100 physical starts within a bank. The table gives intervention minus control in percentage points. The 95% percentile intervals use the registered 20,000-draw bootstrap of shared fresh physical IDs within opponent strata, with all six policies kept together. They quantify variation across starts conditional on these three trained pairs. The adaptive bank has separate starts and provides a secondary generalization measure.

| Policy seed | Fresh interception, 95% interval | Fresh prevention, 95% interval | Adaptive interception | Adaptive prevention |
|---|---:|---:|---:|---:|
| 1843001101 | +24 [+16, +32] | +21 [+9, +33] | +22 | +30 |
| 1843001102 | +11 [+4, +18] | +17 [+3, +31] | +8 | +9 |
| 1843001103 | −7 [−12, −3] | −9 [−18, 0] | 0 | −4 |
| Equal-pair mean | **+9.33 [+5.00, +13.67]** | **+9.67 [+1.67, +17.33]** | **+10.00** | **+11.67** |

All three criteria passed on their registered point estimates. Mean interception exceeded +5 pp, two pairs had strictly positive interception gains, and mean prevention exceeded the −2 pp floor. On the adaptive bank, the six cells yielded 28/300 control versus 58/300 intervention interceptions and 45/300 versus 80/300 preventions. Adaptive prevention was lower than fresh prevention in every cell. The bank comparison includes a change of physical starts as well as opponent. [Terminal counts by seed, arm and outcome](terminal_banks.csv) · [Paired uncertainty](fresh_paired_effects.csv)

![Fresh interception and prevention differences for each pair and the equal-pair mean](fresh_screen.png)

## What the actors learned and retained

Before online collection, the three fitted actors intercepted 21, 25 and 21 of the 100 diagnostic starts. All three controls intercepted zero. Mean step-zero prevention rose from 25.33% in controls to 69.00% after fitting. Mean absolute change in the fitted actors’ log action scale on the fixed 64 demonstration observations was 0.320, 0.194 and 0.104 through their shared features. The supervised objective fitted the deterministic submitted action.

At **both 10,240 and 25,600** online transitions, all three fitted actors intercepted zero diagnostic starts. At 51,200 they intercepted 6, 23 and 0. At 102,400 they intercepted 23, 18 and 14, versus 0, 16 and 17 for the controls. From step zero to the endpoint, intervention interception changed by +2, −7 and −7 pp and prevention by +7, −5 and −11 pp. The corresponding control changes were 0, +16 and +17 pp for interception and +15, +43 and +33 pp for prevention. Across all five checkpoints, normalized interception AUC favored the intervention by +9.05, +8.875 and −6.30 pp. [All six trajectories and outcome decompositions](NUMERICAL_RESULTS.md)

![Diagnostic interception and prevention over five scheduled checkpoints for all six actors](learning_curves.png)

| Policy seed | Step-zero starts intercepted again at terminal | Step-zero starts absent at terminal | Terminal interceptions outside step-zero set | First online interception, control / intervention |
|---|---:|---:|---:|---:|
| 1843001101 | 17/21 | 4 | 6 | None in 102,400 / 28,149 |
| 1843001102 | 17/25 | 8 | 1 | 23,793 / 29,612 |
| 1843001103 | 14/21 | 7 | 0 | 26,838 / 34,298 |

Of 67 initial seed-by-start interceptions, 48 reappeared at the endpoint and 19 were absent. Seven terminal interceptions occurred outside the respective actor's initial set. Some discoveries also disappeared. Seed 1843001102 intercepted three starts outside its initial set at 51,200 and one of those three at the endpoint. Training interceptions across the full allocation were 0 versus 135, 122 versus 237, and 205 versus 139 for control versus fitted actors. Two controls recorded a first online interception before their paired fitted actor. The diagnostic checkpoints measure when a behavior was observed. The intervals between them and the compact replay ledger leave its precise onset and per-minibatch exposure unidentified. [Retention by checkpoint](retention.csv) · [Online discovery and endpoint changes](discovery_and_change.csv)

![Recovery and loss of initially intercepted diagnostic starts and interceptions outside that set](retention.png)

## Consumption and execution identity

| Quantity | Actual |
|---|---:|
| Distinct eligible frozen M4 training rows | 5,194 (3,483 greedy, 1,711 Rush) |
| Supervised Adam updates / row draws | 6,000 / 768,000 across three fitted actors |
| Online simulator transitions | 614,400 including 3,072 uniform warm-up transitions |
| Native actor, critic and temperature updates | 611,328 per optimizer (101,888 per cell) |
| Native replay row draws | 39,124,992 |
| Diagnostic encounters / transitions | 3,000 / 125,111 |
| Fresh encounters / transitions | 600 / 24,295 |
| Adaptive encounters / transitions | 600 / 25,681 |
| Total evaluation encounters / transitions | 4,200 / 175,087 (ceiling 672,000 transitions) |
| All simulator transitions | 789,487 |

The separate supervised fit consumed 3.72 s. The six cells recorded 3,502.44 s of online training and 45.16 s of evaluation and snapshot work. Each control had zero supervised exposure. Both arms had equal online budgets and separate online RNGs after the paired 512-transition warm-up. The estimated benefit applies to this hybrid procedure with additional demonstration data and optimization. Three pairs leave uncertainty about the effect on other training seeds. [Per-cell consumption](costs.csv) · [Reconciled totals](accounting.json)

The single serial CPU LaunchAgent job `org.footballrl.demo-init-sac-v1` ran once with PID and process group 33508, parent 1, and exited with code 0. Submission and inactivity were recorded at 00:35:01 and 12:09:37 CST on December 6, 2026. macOS reported intervening sleep. The native receipt recorded 3,608.754 monotonic seconds since submission. Service inactivity followed receipt creation by 0.975 wall seconds, giving an estimated 3,609.73 s including teardown against the 10,800 s ceiling. The calendar span including host sleep was 11 h 34 min 36 s. The external observer retained 198 samples through elapsed second 2,983.06. Maximum sampled RSS was 329,536 KiB and maximum sampled CPU was 100%. The last process CPU sample was 2,455.67 s. Exact lifetime CPU time and peak RSS remain unavailable. [Submission](submission.txt) · [Exit](exit.txt) · [Sampled resources](resources.csv) · [Clock and coverage](resource_summary.json)

## Authentication and offline readback

The approved research source is `3bbfe5b607e5d70652565d91a4fd9a86f9e62777` and its frozen scientific baseline is `27527610ce9f31cf62d5ba95ccd2f526e74a1114`. Entry preflight authenticated the 35 registered files and M4 dataset. Readback verified the registration, all three pairs' initial state and warm-up identity, all six native reports, checkpoint counters, 30 actor snapshot hashes, the registered evaluation-isolation witnesses and the exact bank census. It reconstructed the native decision and conditional intervals from the saved outcomes. [Entry preflight](preflight.json) · [Paired witnesses](pair_witnesses.json) · [Snapshot identities](snapshots.csv) · [Offline readback source](readback.py)

| Artifact | SHA-256 |
|---|---|
| Registration | `653b427a978fdc2e84eb73bfd4d6c32f652055d6b53d3a2e3330346a17758e58` |
| Frozen demonstration dataset | `9cc8b63ce4f3c3d18c28657a900903686f75482de556b328b7c732816217eae2` |
| Native terminal receipt | `2aba1e625ede853579ef233b1099d179472b16a0ec1ceb088a0d8698752af82b` |
| Raw inventory | `75e0771d64af1dcf26f5151abdee1380ee114fe7fdfd2d0ef655635de14c4ab4` |

The raw inventory covers all 138 files in the closed namespace. The evidence archive preserves 137 original files byte-for-byte, including all six reports, checkpoint weights, ledgers and execution records. The remaining file is the Matplotlib font cache, identified in the inventory. Check archive members against the inventory and the published files against the SHA-256 list. [Native evidence archive](native_evidence.zip) · [Raw inventory](raw_inventory.csv) · [Published file hashes](evidence.sha256)
