# Continuing imitation during demonstration-initialized SAC

**The fixed 0.10 auxiliary imitation loss failed its registered screen. Keep ordinary demonstration-prefitted SAC in the final recipe.** Continuing imitation brought forward the first stochastic training interception in every pair. At deterministic deployment, it improved fresh interception in two pairs and reduced it in the third. The equal-pair gain was **+1.33 percentage points** against a required **+5**. [Sealed protocol](../PROTOCOL.md) · [Complete numerical tables](NUMERICAL.md)

## Terminal assessment

Both arms used the same prefit within each pair. Each endpoint faced the same 200 fresh starts (100 direct, 100 dribbling) and 100 adaptive starts. The table gives successes per assigned seed–start encounter. Equal arm denominators make these rates equal to the mean of the three seed rates. All terminal assessments used the native deterministic policy.

| Deployment and measure | Ordinary | Auxiliary | Difference in pp, conditional 95% interval |
|---|---:|---:|---:|
| Fresh interception | 111/600 (18.50%) | 119/600 (19.83%) | +1.33 [−0.67, +3.33] |
| Fresh prevention | 385/600 (64.17%) | 414/600 (69.00%) | +4.83 [−0.17, +9.83] |
| Adaptive interception | 36/300 (12.00%) | 40/300 (13.33%) | +1.33 [−1.00, +3.67] |
| Adaptive prevention | 58/300 (19.33%) | 68/300 (22.67%) | +3.33 [−0.67, +7.33] |

| Policy seed | Fresh interception Δ pp | Fresh prevention Δ pp | Adaptive interception Δ pp | Adaptive prevention Δ pp |
|---|---:|---:|---:|---:|
| 2102540001 | +2.50 | −3.50 | −2.00 | +1.00 |
| 2102540002 | +7.00 | +20.00 | +8.00 | +13.00 |
| 2102540003 | −5.50 | −2.00 | −2.00 | −4.00 |

Two of three fresh interception differences were strictly positive, and the mean fresh prevention difference exceeded the −2 pp floor. Both safeguards passed. Adaptive outcomes were prespecified for reporting. Seed 2102540002 contributed most of the prevention improvement on each bank. Fresh saves increased from 274 to 295 and goals fell from 215 to 186. Adaptive saves increased from 22 to 28 and goals fell from 242 to 232. With zero misses on both banks, active defense (interceptions plus saves) equaled prevention.

The 20,000-draw bootstrap resamples shared physical starts, keeping all six policies together and preserving opponent strata on the fresh bank. Its intervals condition on the three trained pairs. They quantify uncertainty across starts and leave variation across future training seeds unmeasured. Absolute rates, decompositions and all seed-specific intervals are in the [numerical tables](NUMERICAL.md).

## Retention and discovery

The paired prefits intercepted 20, 20 and 19 of 64 diagnostic starts at step zero. By 10,240 online steps ordinary SAC had lost all 59 initial seed–start successes. Auxiliary SAC retained one. The table counts the original successes intercepted again at the last checkpoint.

| Policy seed | Initial successes | Ordinary at 102,400 | Auxiliary at 102,400 | Final interceptions outside the initial set, ordinary / auxiliary |
|---|---:|---:|---:|---:|
| 2102540001 | 20 | 16 | 20 | 2 / 3 |
| 2102540002 | 20 | 4 | 6 | 2 / 2 |
| 2102540003 | 19 | 16 | 13 | 4 / 2 |

Of the original 59 successes, ordinary SAC intercepted 36 again at the endpoint (61.0%) and auxiliary SAC intercepted 39 (66.1%). All 36 ordinary successes and 38 of the 39 auxiliary successes had disappeared at an observed checkpoint. The dominant pattern was reacquisition. At 25,600 steps ordinary SAC intercepted 4 of 192 diagnostic seed–start encounters and auxiliary SAC intercepted 39. By the endpoint the totals were 44 and 46. The repeated diagnostic starts describe these learning trajectories. The fresh bank supplied the decision.

During stochastic online collection, first interceptions occurred at steps 41,491 / 27,099, 49,087 / 27,372 and 40,339 / 27,343 (ordinary / auxiliary). Across completed episodes beginning after uniform warm-up, interception rates were 3.61% / 10.21%, 0.47% / 2.58% and 7.73% / 8.22%. Policies and episode lengths changed during collection, so these rates describe training behavior. The protocol allocated deterministic deployment at checkpoints and on terminal banks. A stochastic endpoint effect remains unmeasured. The [checkpoint and training tables](NUMERICAL.md) include replay exposure, pre-release closing speed and time on the keeper boundary.

## Optimization and resource accounting

The frozen demonstration pool contained 3,483 greedy and 1,711 Rush rows. Within each pair the initial learner, post-prefit learner, step-zero diagnostic ledger and 512-transition uniform warm-up matched. Both actors received 2,000 supervised updates of 128 rows, then began native SAC with empty optimizer state. The additional imitation term differentiated the mean squared error between the squashed actor mean and submitted demonstration actions. Each treated actor used 128 additional rows per native actor update and one Adam step on the summed gradient. Control actors consumed zero continuing demonstration draws.

| Consumption | Actual |
|---|---:|
| Supervised initialization | 12,000 updates, 1,536,000 demonstration row draws |
| Online training | 6 × 102,400 = 614,400 transitions |
| Native actor, critic and temperature Adam updates | 101,888 each per cell, 611,328 each overall |
| Native replay sampling | 39,124,992 row draws across six cells |
| Continuing imitation | 305,664 extra batches, 39,124,992 additional demonstration row draws across three cells |
| Diagnostics | 1,920 encounters, 83,775 transitions |
| Terminal fresh | 1,200 encounters, 46,346 transitions |
| Terminal adaptive | 600 encounters, 23,631 transitions |
| Total evaluation | 3,720 encounters, 153,752 of 595,200 allowed transitions |
| Combined simulator use | 768,152 of 1,209,600 allowed transitions |
| Native elapsed / R6 protected debit | 3,253.334 s / 3,257.083 of 10,800 s |

The treated actors' cumulative mean unweighted imitation MSEs were 0.02170, 0.01799 and 0.02525 in seed order. Each cell recorded 796 gradient samples, one every 128 updates. Mean actor gradient norms were 0.03842 / 0.07030, 0.04727 / 0.06406 and 0.04816 / 0.07318 (ordinary / auxiliary). The treated measurements describe the combined gradient. Its separate SAC and imitation components and their alignment were unmeasured. The imitation hook consumed 176.58 s across three cells, included in online time. Online training took 1,512.42 s for ordinary SAC and 1,692.83 s for auxiliary SAC. These timings describe one M1. The comparison includes the extra supervised exposure.

## Execution and custody

R6 dispatched one serial worker in the detached checkout at `a109dde447affe57011562c3dc05c3c6fe88ed00`. The approved native command was `results/r2_wave2/auxiliary/runner.py --mode execute --seal 16e87e03db5c3d819a83f275432ee41cf9a1948bc70310084361de918ff83128`. Claim `d1923aa250474cc291525dcf1dc95da4` entered at 18:36:30 CST on December 6, 2026, and exited 0 at 19:30:47. The process ID was 88185 and the supervisor ID was 88168. At acquisition, 19,349.58 s remained to the 23:59 cutoff. The full protected window fit. The single-thread M1 was on AC, with 5,140,217,856 bytes of available RAM and 36,375,236,608 bytes of free disk. The only resource debit for this execution was the protected claim. [R6 independent verification](https://github.com/assortedsphinx6/football-1v1-rl/blob/a1179302a50ae6c952d3e10b8271e79d56d68cef/results/protected_sac_qa/HANDOFF.md)

| Custody item | SHA-256 |
|---|---|
| Native registration | `16e87e03db5c3d819a83f275432ee41cf9a1948bc70310084361de918ff83128` |
| Final R7 reservation | `8f787b3b27249b12af014e09f6fb3385006b40495b3506c79f1cdee35df6250c` |
| R2 zero-step preflight | `b5cd41654d82a5b7e498fed40168ce69d8515582b3f0a768aedc04fceb7410ee` |
| Native completion receipt | `9d0840d7e33e3017410fb40d78efb0a448e8c1ed8148345c48dfe88b89da258c` |
| 158-file native archive | `17a9e59c50f25fb6887e42ef49b6cd0ca524638872af6544d1a105833f6a7a45` |
| R2 independent readback | `1305abafb62363d84ae06b2b8d1a24e1b2b416998076604ea9ba382022bb7e1a` |
| R6 independent QA receipt | `441a18dd186b6da62ab4e16761620ce3cde07aaf64c1bca3d948a698258c6717` |

Preflight authenticated four native source files, 50 prior inputs, the dataset, environment and runtime. It exercised passing and failing receipt serialization with NumPy analysis outputs, verified exclusive file creation and confirmed the output namespace was fresh. The archive contains the original training and evaluation ledgers, paired witnesses, 30 actor snapshots, six terminal policy and optimizer states, and receipts. The readbacks verified assignments, evaluation isolation witnesses, optimizer clocks, auxiliary index hashes, retention and the registered intervals using saved evidence. R7 independently matched the 158 archive members and six scheduler events and reproduced the R2 readback byte for byte from a fresh extraction. [Custody manifest](custody.json) · [R2 readback](readback.json) · [R6 receipt](r6-qa.json) · [Release and exit](00000062-release.json)

To reproduce the published tables and assessment from the archive, start in this directory. Use Python 3.11.4, NumPy 2.2.6 and CPU PyTorch 2.9.1. The scratch directory receives the extracted files and regenerated outputs.

```sh
shasum -a 256 -c evidence.sha256
audit_dir=$(mktemp -d)
unzip -q native_evidence.zip -d "$audit_dir/raw"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python -IB readback.py "$audit_dir/raw" > "$audit_dir/readback.json"
cmp readback.json "$audit_dir/readback.json"
python -IB tables.py > "$audit_dir/NUMERICAL.md"
cmp NUMERICAL.md "$audit_dir/NUMERICAL.md"
```

**Owner checklist disposition.** Close the protected auxiliary SAC study as complete with a failed adoption screen. Retain the existing demonstration-prefit SAC recipe. R2c and final integrated training remain separate owner decisions.
