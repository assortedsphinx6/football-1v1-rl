# Protected SAC execution and independent QA

The owner released one serial M1 CPU experiment comparing ordinary demonstration-prefit SAC with the same learner plus a continuing 0.10-weight imitation loss. Each of the three matched pairs has two 102,400-transition arms. Both arms start from the same prefit actor and use the same 512-transition warm-up. The auxiliary arm draws 128 additional demonstration rows per native actor update. One native Adam step consumes the combined actor gradient. The frozen V1 specification, deterministic evaluation and registered stopping rule apply. [Scientific protocol](https://github.com/assortedsphinx6/football-1v1-rl/blob/a109dde447affe57011562c3dc05c3c6fe88ed00/results/r2_wave2/auxiliary/PROTOCOL.md)

## Release and resource ledger

| Gate | Verified value |
|---|---|
| Detached scientific checkout | `football-1v1-rl-r2-sac-protected` at `a109dde447affe57011562c3dc05c3c6fe88ed00` |
| Native registration SHA-256 | `16e87e03db5c3d819a83f275432ee41cf9a1948bc70310084361de918ff83128` |
| R7 runnable reservation SHA-256 | `8f787b3b27249b12af014e09f6fb3385006b40495b3506c79f1cdee35df6250c` |
| R2 green preflight SHA-256 | `b5cd41654d82a5b7e498fed40168ce69d8515582b3f0a768aedc04fceb7410ee` |
| Native command | `results/r2_wave2/auxiliary/runner.py --mode execute --seal 16e87e03db5c3d819a83f275432ee41cf9a1948bc70310084361de918ff83128` |
| Claim | `d1923aa250474cc291525dcf1dc95da4`, one worker, one numerical thread, events 58–61 |
| Host at claim | Apple M1, AC, 5,140,217,856 available RAM bytes, 36,375,236,608 free disk bytes |
| Capacity | 18:36:30.420267 CST on December 6, 19,349.579733 seconds until 23:59. The full 10,800-second protected window fit with 8,549.579733 seconds of calendar margin. |

R6 compared the independent R7 pin, source and native arguments, input and custody hashes, R2 preflight and unused namespace. Under the permanent scheduler mutex it rechecked live resources and other claims, appended the protected window and acquired the exclusive worker. The child verified its parent PID and creation time, own process group and the same registration before entering the pinned runner. At acquisition four historical services were loaded and idle. The supervisor enforced AC, memory, disk and deadline safeguards. A consumed or uncertain claim blocks re-entry. The short-wave ledger closed at 1,384.793671 seconds, and the R2c candidate retains its separate owner-release requirement. [Short-wave handoff and four-block R2c schedule](../wave2_qa/HANDOFF.md)

## Verification procedure

The R6 verifier reads pinned files, saved tensors and terminal ledgers. It compares all six R7 cell envelopes with actual work, regenerates the training reset and auxiliary demonstration index streams, verifies paired witnesses, actor tensors and endpoint optimizer clocks, and rebuilds the paired intervals from terminal outcomes. The percentile calculation uses a shared start-frequency matrix and the existing R6 absolute tolerance of 1e-10 percentage points for floating-point summation. With local custody available, use the R6 environment and the following command after scheduler release. [Independent verifier](readback.py)

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  artifacts/r6-preflight/clean-main/.venv/bin/python results/protected_sac_qa/readback.py
```

The scheduler regression suite passed four tests. The short-wave counter verifier reproduced its original receipt byte for byte (SHA-256 `497c927474ceb32280284ee8cac46aa14ab513c9377d4befb84cfa4613616079`) with the protected claim present. The original short-wave artifacts retain their existing pins. [Scheduler tests](../wave2_qa/test_schedule.py)

## Outcome

The worker completed all six cells and exited 0. Event 62 charged **3,257.082622 protected seconds** (54 min 17 s). The unused 7,542.917378 seconds confer no further dispatch. Total second-wave consumption across separate ledgers is 4,641.876293 worker-seconds. Event 63 records independent QA receipt `441a18dd186b6da62ab4e16761620ce3cde07aaf64c1bca3d948a698258c6717`. [Machine-readable QA and resource receipt](../wave2_qa/receipts/r2-sac-long.json)

| Measure | Actual | Registered limit |
|---|---:|---:|
| Online transitions | 614,400 | 614,400 |
| Evaluation encounters | 3,720 | 3,720 |
| Evaluation transitions | 153,752 | 595,200 |
| Combined simulator transitions | 768,152 | 1,209,600 |
| Supervised prefit batches / demonstration row draws | 12,000 / 1,536,000 | 12,000 / 1,536,000 |
| Native actor / critic / temperature Adam steps | 611,328 each | 611,328 each |
| Native replay row draws across both arms | 39,124,992 | 39,124,992 |
| Additional imitation batches / row draws in auxiliary arms | 305,664 / 39,124,992 | 305,664 / 39,124,992 |

Across three cells per arm, ordinary SAC spent 1,512.42 s online (203.1 training transitions/s), and auxiliary SAC spent 1,692.83 s online (181.5/s). Checkpoint evaluation took 19.27 s and 17.47 s respectively. End-to-end worker time includes both arms, runtime entry, prefits, checkpointing, native reconciliation and release. No numerical worker overlapped this claim.

**Continuing imitation missed the registered +5 percentage-point fresh-interception threshold.** It raised equal-pair interception from 18.50% to 19.83% on the 200 fresh starts. Two pairs improved, and the aggregate prevention change passed its −2 pp floor.

| Deployment and measure | Ordinary | Auxiliary | Paired difference, pp | Conditional 95% interval, pp |
|---|---:|---:|---:|---:|
| Fresh interception | 18.50% | 19.83% | +1.33 | −0.67 to +3.33 |
| Fresh prevention | 64.17% | 69.00% | +4.83 | −0.17 to +9.83 |
| Adaptive interception | 12.00% | 13.33% | +1.33 | −1.00 to +3.67 |
| Adaptive prevention | 19.33% | 22.67% | +3.33 | −0.67 to +7.33 |

The three fresh interception differences were **+2.5, +7.0 and −5.5 pp** in registered seed order. Each interval resamples shared physical starts 20,000 times and conditions on these three trained pairs. The 100 adaptive starts use a separate unstratified resample. Active defense equaled prevention on both terminal panels. The readback matched the 24 reported intervals, including seed-level intervals. This run measures stochastic training on one M1 and deterministic deployment. Cross-device training variation remains unmeasured.

R6 authenticated all 50 prior Git inputs, four native source files, the frozen dataset and its 3,483 greedy plus 1,711 Rush training rows. It matched the paired initialization, prefit, warm-up and initial diagnostic witnesses, all 30 actor snapshots and all six policy/optimizer endpoints. Separate ledger checks verified the actual training reset stream, the hash of every auxiliary demo-index stream at each checkpoint, per-cell optimizer exposure, evaluation assignments, diagnostic retention and the registered decision. Independent verification used zero simulator interactions and zero optimizer updates. All six final regression tests passed, including rejection of a duplicated assessment start and of changed actor tensors after recomputing the file digest. [Readback tests](test_readback.py)

## Published archive

R6 independently read R2 publication `4c09ccda1ebed0e8109a7f62277eb05543e39ed7` from Git. All 158 archive members matched the original local files byte for byte, and the member sizes and SHA-256 values matched the custody manifest. The 948,158-byte archive has SHA-256 `17a9e59c50f25fb6887e42ef49b6cd0ca524638872af6544d1a105833f6a7a45`. R6 also matched the published native completion, both release gates, all six scheduler events, its own QA receipt, and R2's independent accounting and screen. Repeating the R6 verifier after recording event 63 reproduced its receipt byte for byte. [Archive comparison](publication.json) · [Comparison code](publication.py) · [R2 scientific handoff](https://github.com/assortedsphinx6/football-1v1-rl/blob/4c09ccda1ebed0e8109a7f62277eb05543e39ed7/results/r2_wave2/auxiliary/empirical/HANDOFF.md)
