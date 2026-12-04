# Official final evaluation · coordinator handoff

Rush had the highest absolute prevention on both banks, 84.0% IID and 42.0% adaptive. Greedy reached 73.9% and 34.2%. Both exceeded every learned checkpoint on both banks. SAC seed 1 reached 72.4% and 27.2%. Its adaptive prevention comprised 103 pre-shot interceptions and 33 saves in 500 encounters. Once a shot occurred its conditional save rate was 33/397 (8.31%). All three PPO checkpoints conceded all 500 adaptive goals. The angle-aware heuristic also dropped sharply, from 54.3% to 0.8%. Stationary and random achieved 24.6% and 27.3% IID and zero adaptive prevention.

## Execution and integrity

The primary checkout began clean on integrated main a07c8e0f7a2e4e0bb42fcafe979288eca29450bc. A process scan found no duplicate active football runner. Pip check passed. The local .venv imported the primary src package. The frozen-model precheck verified dependency pins, source hashes, six model identities, finite weights, optimizer counters and all six checkpoint hashes. The approved configuration and set digests were ad054ab63c9de8fc16b48281a61e4786447e6248c821c9b41655764d706d6644 and 26a0eca2aed8835b25ed8221d8b001e2983af5c2217872890153b092b920f09a.

Ran the requested caffeinate-wrapped football_rl.official final invocation once with the official-01 set, approved digest, a fresh final-01 directory, OMP/MKL thread limits of one and the local Matplotlib cache. The command exited successfully. The frozen runner recorded 112.842 seconds for evaluation and ledger writing, excluding setup and checkpoint validation. All 16,500 episodes resolved in 691,717 simulator steps. No learner updates, checkpoint changes, tuning, offline work or repeated reserved evaluation occurred.

The verifier independently checked each policy’s 500 even direct IDs, 500 odd dribbling IDs and 500 adaptive IDs, all rewards, outcome labels, step bounds and terminal/truncation flags. Each policy/ID pair occurred exactly once. Every reported count, rate, mean return, step sum and gap reconciled. All six binary checkpoint hashes matched the authenticated training manifests again after execution. The original manifest and exact decompressed ledger bytes are preserved. No execution deviations or blockers were found.

## Seed and scenario variation

PPO IID prevention averaged 34.17% (sample SD 2.91 points) and adaptive prevention 0% (SD 0). SAC averaged 53.37% (SD 16.73) and 10.40% (SD 14.69). Mean IID-minus-adaptive gaps were 34.17 and 42.97 points. SAC minus PPO differences at seeds 0/1/2 were +3.5/+40.3/+13.8 IID points and 0/+27.2/+4.0 adaptive points. SAC’s adaptive mean depends heavily on seed 1. These are three training seeds in a simulated task.

paired_scenarios.csv gives approximate 95% normal intervals for differences in prevention among fixed checkpoints or against each heuristic. The observation is the difference of two binary outcomes on the same scenario. IID gives equal weights to independent direct and dribbling strata. For SAC seed 1 versus paired PPO the adaptive difference is +27.2 points (23.3 to 31.1). Intervals quantify scenario sampling conditional on the policies. They exclude training-seed uncertainty, assume representative independent scenario draws within opponent, and have no multiple-comparison correction. An all-zero observed difference yields zero empirical variance; such a degenerate interval cannot establish population equivalence. The across-seed SDs describe variation among the three trained policies.

## Reproduce the evidence checks

From the primary repository root run `MPLCONFIGDIR="$PWD/artifacts/mpl" .venv/bin/python results/m3_final/verify.py`. This reads the saved final ledger and frozen training manifests and performs no simulation. The package includes the original evaluation.json, episodes.csv.gz, per-policy and across-seed outcome tables, paired contrasts, and two vector figures. Rates in CSVs are fractions except columns marked pp. Prevention counts saves, interceptions and misses among resolved encounters. Conditional shot-save uses saves divided by saves plus goals plus misses. No misses or truncations occurred.

## Results by policy and opponent

Each row below reports prevention and conditional shot-save as percentages. IID combines direct and dribbling. The full row-level evidence remains in the compressed ledger.

| Policy | Opponent | Goals | Saves | Interceptions | Prevention | Conditional save |
|---|---|---:|---:|---:|---:|---:|
| angle | iid | 457 | 543 | 0 | 54.3% | 54.30% |
| angle | direct | 227 | 273 | 0 | 54.6% | 54.60% |
| angle | dribbling | 230 | 270 | 0 | 54.0% | 54.00% |
| angle | adaptive | 496 | 4 | 0 | 0.8% | 0.80% |
| greedy | iid | 261 | 501 | 238 | 73.9% | 65.75% |
| greedy | direct | 142 | 258 | 100 | 71.6% | 64.50% |
| greedy | dribbling | 119 | 243 | 138 | 76.2% | 67.13% |
| greedy | adaptive | 329 | 38 | 133 | 34.2% | 10.35% |
| ppo-s0 | iid | 625 | 375 | 0 | 37.5% | 37.50% |
| ppo-s0 | direct | 318 | 182 | 0 | 36.4% | 36.40% |
| ppo-s0 | dribbling | 307 | 193 | 0 | 38.6% | 38.60% |
| ppo-s0 | adaptive | 500 | 0 | 0 | 0.0% | 0.00% |
| ppo-s1 | iid | 679 | 321 | 0 | 32.1% | 32.10% |
| ppo-s1 | direct | 346 | 154 | 0 | 30.8% | 30.80% |
| ppo-s1 | dribbling | 333 | 167 | 0 | 33.4% | 33.40% |
| ppo-s1 | adaptive | 500 | 0 | 0 | 0.0% | 0.00% |
| ppo-s2 | iid | 671 | 329 | 0 | 32.9% | 32.90% |
| ppo-s2 | direct | 342 | 158 | 0 | 31.6% | 31.60% |
| ppo-s2 | dribbling | 329 | 171 | 0 | 34.2% | 34.20% |
| ppo-s2 | adaptive | 500 | 0 | 0 | 0.0% | 0.00% |
| random | iid | 727 | 273 | 0 | 27.3% | 27.30% |
| random | direct | 362 | 138 | 0 | 27.6% | 27.60% |
| random | dribbling | 365 | 135 | 0 | 27.0% | 27.00% |
| random | adaptive | 500 | 0 | 0 | 0.0% | 0.00% |
| rush | iid | 160 | 597 | 243 | 84.0% | 78.86% |
| rush | direct | 86 | 314 | 100 | 82.8% | 78.50% |
| rush | dribbling | 74 | 283 | 143 | 85.2% | 79.27% |
| rush | adaptive | 290 | 76 | 134 | 42.0% | 20.77% |
| sac-s0 | iid | 590 | 410 | 0 | 41.0% | 41.00% |
| sac-s0 | direct | 300 | 200 | 0 | 40.0% | 40.00% |
| sac-s0 | dribbling | 290 | 210 | 0 | 42.0% | 42.00% |
| sac-s0 | adaptive | 500 | 0 | 0 | 0.0% | 0.00% |
| sac-s1 | iid | 276 | 552 | 172 | 72.4% | 66.67% |
| sac-s1 | direct | 126 | 297 | 77 | 74.8% | 70.21% |
| sac-s1 | dribbling | 150 | 255 | 95 | 70.0% | 62.96% |
| sac-s1 | adaptive | 364 | 33 | 103 | 27.2% | 8.31% |
| sac-s2 | iid | 533 | 446 | 21 | 46.7% | 45.56% |
| sac-s2 | direct | 265 | 224 | 11 | 47.0% | 45.81% |
| sac-s2 | dribbling | 268 | 222 | 10 | 46.4% | 45.31% |
| sac-s2 | adaptive | 480 | 8 | 12 | 4.0% | 1.64% |
| stationary | iid | 754 | 246 | 0 | 24.6% | 24.60% |
| stationary | direct | 381 | 119 | 0 | 23.8% | 23.80% |
| stationary | dribbling | 373 | 127 | 0 | 25.4% | 25.40% |
| stationary | adaptive | 500 | 0 | 0 | 0.0% | 0.00% |
