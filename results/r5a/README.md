# R5a offline learning on 300 and 1,500 demonstrations

Five times as many demonstrations improved IQL’s fresh in-distribution goal prevention in each of three paired fits, by 4, 2 and 10 percentage points. BC improved in two pairs and declined in the third. At 1,500 demonstrations the methods finished within 0.17 points on average. The interaction is too uncertain to establish that IQL benefits more from additional data.

| Fresh endpoint | 300 demos | 1,500 demos | Large minus small, pp | Paired effects by fit seed, pp | Conditional 95% interval, pp |
|---|---:|---:|---:|---|---:|
| IID BC | 58.33% | 60.50% | +2.17 | +4.5, +5.0, −3.0 | [−1.33, +5.67] |
| IID IQL | 55.33% | 60.67% | +5.33 | +4.0, +2.0, +10.0 | [+1.17, +9.50] |
| IID IQL minus BC | −3.00 pp | +0.17 pp | +3.17 | −0.5, −3.0, +13.0 | [−0.83, +7.33] |
| Adaptive BC | 16.00% | 20.33% | +4.33 | +5, −1, +9 | [+0.33, +8.67] |
| Adaptive IQL | 15.67% | 21.67% | +6.00 | +4, −2, +16 | [+2.67, +9.67] |

Each of the 12 deterministic terminal policies faced the same 200 IID starts (100 direct and 100 dribbling) and 100 separate adaptive starts. All 3,600 assessments resolved with saves, interceptions or goals. On IID, BC’s size effect combined +3.50 points in interceptions with −1.33 in saves. IQL gained +1.67 in interceptions and +3.67 in saves. The three IID contrasts were co-primary. Intervals use 10,000 shared whole-start resamples, stratified by IID opponent, and hold the three paired seeds and the nested dataset draw fixed. They are unadjusted for multiplicity. The third fit pair accounts for the positive mean interaction. [Endpoint counts](endpoints.csv) · [Contrasts, per-seed effects and seed SDs](summary.json) · [Prospective protocol](PROTOCOL.md)

## Demonstrations, coverage and label conflicts

| Dataset | Train / validation starts | Train / validation episodes | Train / validation rows | Train / validation flight rows |
|---|---:|---:|---:|---:|
| Nested 300 | 96 / 24 | 240 / 60 | 9,393 / 2,701 | 1,427 / 266 |
| Full 1,500 | 480 / 120 | 1,200 / 300 | 46,258 / 11,967 | 6,475 / 1,686 |

The full collection comprised 300 four-policy common starts and 300 additional greedy starts. The nested subset used 60 common and 60 extra starts chosen before collection. The frozen readback checked every nested column against the parent rows, including the prospective partition. Only the contiguous episode index was renumbered. Direct and dribbling episode counts balance within each partition at both sizes. The trained models sampled 640,000 rows each, averaging 68.1 draws per distinct eligible training row at 300 and 13.8 at 1,500. The two arms therefore also differ in repetition per row. [Explicit allocation](../../configs/r5a_assignments.json) · [Frozen digests](frozen.json) · [Pre-fit authentication](dataset_pair_receipt.json)

| Behavior | Episodes | Rows | Saves | Interceptions | Goals | Collection prevention |
|---|---:|---:|---:|---:|---:|---:|
| Greedy | 600 | 21,884 | 315 | 149 | 136 | 77.33% |
| Rush | 300 | 10,650 | 187 | 67 | 46 | 84.67% |
| Angle | 300 | 12,548 | 153 | 0 | 147 | 51.00% |
| Random | 300 | 13,143 | 75 | 0 | 225 | 25.00% |

The assigned demonstration mixture prevented 946/1,500 goals (63.07%). These outcomes come from the collection starts. All 216 interceptions came from greedy or Rush, and neither dataset contained a miss or timeout. Random accounted for 20% of episodes but 22.57% of rows. Uniform-row fitting consequently gives random trajectories more weight than their episode share. The manifests include action boundary mass, components, keeper depth/lateral histograms and outcomes by behavior, opponent and partition. [Full coverage](manifest-1500.json) · [Nested coverage](manifest-300.json)

On all 300 common resets, four controllers received exactly the same 14 observed inputs and submitted four distinct action labels. On the 60 common validation resets, mean pairwise command distance ranged from 0.067 for greedy versus Angle to 1.283 for greedy versus random. An exploratory exact-byte comparison within each physical start found no later shared observations across behaviors. Direct label conflicts are measurable at reset. Similar states after divergence require a different definition of matching. [Reset contrasts](summary.json) · [Matched-state census](shared_states.json)

## Learning and critic diagnostics

The large-data BC validation command RMSE fell from 0.679 to 0.314 in possession and from 0.682 to 0.483 in flight. IQL ended at 0.313 and 0.493 respectively. Most possession improvement occurred by update 500. Both methods retained greater flight error. Each registered curve uses that arm’s validation partition. An additional endpoint check on the identical 2,701 nested validation rows showed modest possession improvements with more data but slightly larger flight RMSE for both methods (BC 0.4900→0.4947, IQL 0.4931→0.5024). Improvement in fresh goal prevention thus coexists with worse command imitation on that flight subset. [Learning curves](curves.csv) · [Identical-row check](matched_validation.json)

![Validation command and Bellman errors through 5,000 minibatches](validation-curves.png)

IQL’s large-data endpoint validation Bellman RMSE using the minimum target Q was 0.036 in possession and 0.273 in flight. Flight RMSE was 0.248 at update 2,500 and rose toward the fixed endpoint. Across three large-data fits, 338/5,058 flight row–fit predictions fell outside the attainable discounted return range [−1,1], versus 9/30,843 in possession. These are repeated predictions on 1,686 and 10,281 distinct rows. An exploratory check against observed discounted demonstration returns found mean flight overprediction of 0.124–0.157 by seed. Subsequent actions follow the recorded demonstrator, so this comparison cannot identify the value ranking of alternate actions under common continuation. It motivates the controlled R5b ranking test. [Observed-return diagnostics](validation_mc.json) · [Full curves and range counts](curves.csv)

## Execution and authentication

R6 independently reconstructed the original inventory without the historical ZIP, authenticated all 25 expanded members and 20,366 exclusions, reproduced all 300 ordered historical assignments and rejected five tampering cases with zero forbidden calls. The original M4 source and evidence remain at their existing paths. Accessible worktrees and ref tips were audited for collisions. Unrecorded external private activity remains outside that audit. [Independent R6 receipt](https://github.com/assortedsphinx6/football-1v1-rl/blob/64f4f9e34e42b48532d6efac36b7d52076018fd3/results/r6_compute/r5_readback.json) · [Namespace audit](namespace.json)

The registered source is e1974b05d261f836daa9e90cd569a877d80359d9. The collector is de386144dc908126b4dc4c843a014fa232939698. The supervisor launched once on one CPU numerical thread with 41.54 GiB free disk and 3.14 GiB free plus reclaimable memory. Collection used 58,225 simulator steps, offline fitting used zero, and fresh deployment used 151,498. All 12 fits performed 5,000 minibatches of 128, totaling 60,000 minibatches and 7.68 million sampled rows. The 120,000 Adam steps comprise 60,000 actor, 30,000 value and 30,000 joint-critic updates. The paired methods matched initial actor, manifest and row-index hashes at each size/seed. IQL uses more optimizer work per minibatch. External elapsed time through readback was 352.17 seconds within the 10,800-second cap. [Launch and source hashes](launch.json) · [Fit and isolation receipts](fits.json) · [Stage timings](timing.json)

The private release archive contains both transition arrays, all 12 model and optimizer checkpoints, diagnostics, raw begin/end journals and the full run index. The 51-member archive is 5,509,604 bytes with SHA-256 `cd22e0c8bdb597564709320588e3b98989e3e8c93c0aef64705c99267f70d3de`. To reproduce the static checks, extract the archive into the research checkout, keep the ZIP at `artifacts/r5a-v1-evidence.zip`, and use the pinned Python 3.11 dependencies. Both commands read saved evidence and require zero simulator access. [Evidence release](https://github.com/assortedsphinx6/football-1v1-rl/releases/tag/research-r5a-evidence-v1) · [Raw file manifest](files.json)

```sh
PYTHONPATH=src python scripts/r5a/readback.py
PYTHONPATH=src python scripts/r5a/evidence_receipt.py
```

The owner can close the R5 portability, registration, execution and readback items. R5b remains a decision. Flight is the minority phase and carries the largest Bellman residuals, making the static critic ranking screen and a matched phase-weighting control especially relevant. The crossed-seed design addresses the large variability in the size interaction. Separate protocols quantify the budgets and distinguish mixture quality, state coverage, continuation effects and random-stream variation. [R5b designs and decision gates](R5b.md)
