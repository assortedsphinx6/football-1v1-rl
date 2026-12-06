# D1 terminal fresh readback

The two complete fresh seed pairs favor low initial temperature by **+2 and +4 percentage points** in prevention. Across these two pairs the equal-seed difference is +3 pp (descriptive paired 95% interval −7 to +13). The accepted three-pair early diagnostic comparison remains negative at +2.50 pp against its +5 pp criterion.

| Seed | Temperature arm | Goals | Saves | Interceptions | Misses | Prevention |
|---|---|---:|---:|---:|---:|---:|
| 101 | Control | 57 | 43 | 0 | 0 | 43% |
| 101 | Low | 55 | 44 | 1 | 0 | 45% |
| 103 | Control | 70 | 30 | 0 | 0 | 30% |
| 103 | Low | 66 | 34 | 0 | 0 | 34% |
| 102 | Control only | 59 | 41 | 0 | 0 | 41% |

Each cell contains the same 100 ordered physical IDs. Seed 101 had 28 paired gains and 26 losses (interval −12 to +16 pp). Seed 103 had 30 gains and 26 losses (−11 to +18 pp). Intervals resample the 50 starts within each opponent with replacement 20,000 times using seed 131, keeping each ID together across arms and seeds. They describe start variability conditional on the observed policies. The observed seed 101 fresh interception and seed 103 control's zero fresh interceptions illustrate the dependence of the terminal interception measurements on the start bank.

Seed 102's missing intervention can take any prevention rate from 0% to 100%. Thus the equal-weight **three-pair terminal fresh difference lies in [−11.67, +21.67] pp** on this bank. These are identification bounds, separate from sampling uncertainty. The missing ledger and seed 102 intervention's final isolation remain unresolved. The original invocation retains its interrupted status and maximum uncertainty debit.

The offline reader matched each complete ledger, snapshot and metadata file to the manifest from accepted commit `2e3c5d0349ab81906feaa1fda568a040ac6e428e`, then checked snapshot and learner identities against the accepted terminal snapshot audit. All 500 rows passed ID, outcome and horizon checks. Scientific readback used zero interactions or optimizer steps. [Exact hash and outcome receipt](results.json) · [Read-only calculation](readback.py)
