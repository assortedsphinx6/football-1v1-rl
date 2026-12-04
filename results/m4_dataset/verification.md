# M4 official demonstration dataset

**GO for independent review of the six fixed-budget offline fits.** Exactly one collection completed in 6.327 seconds, including startup, inventory, simulation and export inside the CLI timer. No optimization, smoke rerun, development encounter or reserved evaluation occurred.

## Freeze

The clean preflight HEAD and remote preflight branch matched `e679ec1d79f3d91527a050d6404062e0b5e4b212`. Main remained at `615b96c9e4b75461eeb52b90728ebf2f0b1f9fe7`. The accepted [configuration](../../configs/m4_offline.json) is m4-mixed-paired-v1, SHA-256 `6d2b9ac15ff98226d3d4d685ab5e4d7e7e7b4ec34986575d8111093fd7a55e9a`. The [exclusion snapshot](../m4_preflight/excluded_ids.json.gz) matched `e30b3b5459326c7e612e939788783f870307c955a6c3962639fc18682bcc1553`. All 20,366 IDs reconciled, including both Phase B smoke IDs. No additions, removals or known collisions. Historical checker records with only aggregate counts limit the exclusion guarantee.

Python 3.11.4 imported the primary checkout. All 11 pinned dependencies and pip check passed. Before collection, the accepted read-only Phase B verifier authenticated source hashes, eight saved smoke episodes, 276 transitions and four synthetic checkpoints. The observer invoked the existing official module as __main__ with its approved CLI arguments and train-only output path. OMP and MKL threads were each set to one.

The original files remain under `/Users/assortedsphinx/Desktop/1V1 Football/football-1v1-rl/artifacts/m4-mixed-paired-v1/dataset-01/`. All seven original files are included byte-for-byte here. [File sizes and SHA-256](files.json) also identifies the separate observer receipt. At 634,162 bytes, the transition NPZ is small enough to publish directly.

## Allocation and integrity

All checks passed. The independent verifier reproduced PCG64 scenario draws (48101) and grouped splits (48103), then recomputed every behavior command from stored observations, including the per-ID random policy (48102). Sixty common IDs and sixty additional greedy IDs yielded 120 greedy, 60 rush, 60 angle and 60 random episodes, evenly divided between opponents. All behaviors on an ID share initial observations and partition. Train has 96 IDs and validation 24, with zero overlap.

Across 11,433 rows, the observer digests matched each stored observation, submitted action, next observation, reward, outcome, scenario ID and both flags in order. The audit checked normalized bounds, finite values, dtypes, shapes, sparse reward semantics, terminal observations, contiguous rows within episodes, ledger entries, episode index and exact allocation. All file, array and partition fingerprints reconciled. Run the following read-only command from the repository root to reproduce the full table.

```sh
set -o pipefail
.venv/bin/python results/m4_dataset/verify.py | cmp - results/m4_dataset/coverage.csv
```

## Coverage gates

| Criterion | Observed | Result |
|---|---:|---|
| Complete allocation and schema, no split leakage, malformed rows or known collisions | 300 episodes, 120 IDs, 11,433 valid rows | Pass |
| Direct training positives / negatives, minimum 10 each | 80 / 40 | Pass |
| Dribbling training positives / negatives, minimum 10 each | 74 / 46 | Pass |
| Training flight rows, minimum 50 per opponent | 594 direct, 661 dribbling | Pass |
| Training pre-shot interceptions, minimum 10 | 32 | Pass |
| Technical truncations requiring review | 0 | Pass |

## Demonstration outcomes

Prevention counts saves, interceptions and misses among resolved episodes. Every episode resolved and all miss counts are zero. Shares use the respective split denominator. The table includes marginals and behavior-by-opponent strata.

| Split | Behavior | Opponent | Episodes | Rows | Mean length | Episode % | Row % | Goals | Saves | Intercepts | Misses | Trunc. | Prevention % | Mean return | Pre-shot / flight rows |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | all | all | 240 | 9245 | 38.52 | 100.00 | 100.00 | 86 | 122 | 32 | 0 | 0 | 64.17 | 0.283 | 7990 / 1255 |
| train | all | direct | 120 | 4623 | 38.52 | 50.00 | 50.01 | 40 | 56 | 24 | 0 | 0 | 66.67 | 0.333 | 4029 / 594 |
| train | all | dribbling | 120 | 4622 | 38.52 | 50.00 | 49.99 | 46 | 66 | 8 | 0 | 0 | 61.67 | 0.233 | 3961 / 661 |
| train | greedy | all | 96 | 3483 | 36.28 | 40.00 | 37.67 | 24 | 51 | 21 | 0 | 0 | 75.00 | 0.500 | 3133 / 350 |
| train | greedy | direct | 48 | 1712 | 35.67 | 20.00 | 18.52 | 10 | 23 | 15 | 0 | 0 | 79.17 | 0.583 | 1561 / 151 |
| train | greedy | dribbling | 48 | 1771 | 36.90 | 20.00 | 19.16 | 14 | 28 | 6 | 0 | 0 | 70.83 | 0.417 | 1572 / 199 |
| train | rush | all | 48 | 1711 | 35.65 | 20.00 | 18.51 | 7 | 30 | 11 | 0 | 0 | 85.42 | 0.708 | 1581 / 130 |
| train | rush | direct | 24 | 864 | 36.00 | 10.00 | 9.35 | 5 | 10 | 9 | 0 | 0 | 79.17 | 0.583 | 786 / 78 |
| train | rush | dribbling | 24 | 847 | 35.29 | 10.00 | 9.16 | 2 | 20 | 2 | 0 | 0 | 91.67 | 0.833 | 795 / 52 |
| train | angle | all | 48 | 1969 | 41.02 | 20.00 | 21.30 | 18 | 30 | 0 | 0 | 0 | 62.50 | 0.250 | 1638 / 331 |
| train | angle | direct | 24 | 1001 | 41.71 | 10.00 | 10.83 | 9 | 15 | 0 | 0 | 0 | 62.50 | 0.250 | 841 / 160 |
| train | angle | dribbling | 24 | 968 | 40.33 | 10.00 | 10.47 | 9 | 15 | 0 | 0 | 0 | 62.50 | 0.250 | 797 / 171 |
| train | random | all | 48 | 2082 | 43.38 | 20.00 | 22.52 | 37 | 11 | 0 | 0 | 0 | 22.92 | -0.542 | 1638 / 444 |
| train | random | direct | 24 | 1046 | 43.58 | 10.00 | 11.31 | 16 | 8 | 0 | 0 | 0 | 33.33 | -0.333 | 841 / 205 |
| train | random | dribbling | 24 | 1036 | 43.17 | 10.00 | 11.21 | 21 | 3 | 0 | 0 | 0 | 12.50 | -0.750 | 797 / 239 |
| validation | all | all | 60 | 2188 | 36.47 | 100.00 | 100.00 | 29 | 25 | 6 | 0 | 0 | 51.67 | 0.033 | 1841 / 347 |
| validation | all | direct | 30 | 995 | 33.17 | 50.00 | 45.48 | 16 | 14 | 0 | 0 | 0 | 46.67 | -0.067 | 782 / 213 |
| validation | all | dribbling | 30 | 1193 | 39.77 | 50.00 | 54.52 | 13 | 11 | 6 | 0 | 0 | 56.67 | 0.133 | 1059 / 134 |
| validation | greedy | all | 24 | 859 | 35.79 | 40.00 | 39.26 | 8 | 12 | 4 | 0 | 0 | 66.67 | 0.333 | 761 / 98 |
| validation | greedy | direct | 12 | 380 | 31.67 | 20.00 | 17.37 | 4 | 8 | 0 | 0 | 0 | 66.67 | 0.333 | 323 / 57 |
| validation | greedy | dribbling | 12 | 479 | 39.92 | 20.00 | 21.89 | 4 | 4 | 4 | 0 | 0 | 66.67 | 0.333 | 438 / 41 |
| validation | rush | all | 12 | 401 | 33.42 | 20.00 | 18.33 | 3 | 7 | 2 | 0 | 0 | 75.00 | 0.500 | 354 / 47 |
| validation | rush | direct | 6 | 193 | 32.17 | 10.00 | 8.82 | 3 | 3 | 0 | 0 | 0 | 50.00 | 0.000 | 153 / 40 |
| validation | rush | dribbling | 6 | 208 | 34.67 | 10.00 | 9.51 | 0 | 4 | 2 | 0 | 0 | 100.00 | 1.000 | 201 / 7 |
| validation | angle | all | 12 | 453 | 37.75 | 20.00 | 20.70 | 7 | 5 | 0 | 0 | 0 | 41.67 | -0.167 | 363 / 90 |
| validation | angle | direct | 6 | 207 | 34.50 | 10.00 | 9.46 | 4 | 2 | 0 | 0 | 0 | 33.33 | -0.333 | 153 / 54 |
| validation | angle | dribbling | 6 | 246 | 41.00 | 10.00 | 11.24 | 3 | 3 | 0 | 0 | 0 | 50.00 | 0.000 | 210 / 36 |
| validation | random | all | 12 | 475 | 39.58 | 20.00 | 21.71 | 11 | 1 | 0 | 0 | 0 | 8.33 | -0.833 | 363 / 112 |
| validation | random | direct | 6 | 215 | 35.83 | 10.00 | 9.83 | 5 | 1 | 0 | 0 | 0 | 16.67 | -0.667 | 153 / 62 |
| validation | random | dribbling | 6 | 260 | 43.33 | 10.00 | 11.88 | 6 | 0 | 0 | 0 | 0 | 0.00 | -1.000 | 210 / 50 |

The [coverage CSV](coverage.csv) gives both action components’ five-number summaries, exact boundary masses and physical keeper-position ranges for every table row. The [manifest](manifest.json) adds depth and lateral occupancy histograms. Train keeper depth ranged from 0.50 to 10.78 m and lateral position from −4.42 to +5.03 m. Validation ranges were 0.53–10.53 m and −3.16–4.22 m. One training x command equaled −1; all other exact component-boundary counts were zero. Median x commands were −0.919 and −0.917 in train and validation.

This is one mixed behavior dataset. Common starts support comparison while reducing the number of independent initial scenarios. Longer episodes supply more uniform training rows. Only 24 validation IDs are available, with zero direct validation interceptions. Passing coverage thresholds establishes readiness to fit. Learned-policy performance remains unknown. Separate owner approval is required for optimization.
