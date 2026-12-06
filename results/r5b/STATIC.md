# Saved-data diagnostics before second-wave assessment

The frozen R5a pool contained 58,225 transitions. The row-level census assigns the final episode outcome to each row and reports split, observed phase and demonstrator. It counts time spent in trajectories with each outcome, so longer episodes have greater row mass. Earlier R5a coverage was retrospective. The new fitting gate authenticates arrays and split, enforces per-arm numerical requirements and writes the sampling mass of each episode before fitting.

The conflict comparison pairs controllers by physical ID and step in the same partition. Exact comparisons require all observed fields equal. Near comparisons exclude exact matches, require the same observed phase, and use Euclidean calipers of 0.5 m for each of attacker, keeper and ball position and 0.5 m/s for each velocity. The approach preserves time and latent scenario. The number of matched rows depends on how long each pair stays close.

| Validation possession pair | Matched rows | Mean raw action L2 | Mean projected desired speed difference, m/s | Mean one-step effective velocity difference, m/s |
|---|---:|---:|---:|---:|
| Greedy/Rush, exact | 60 | 0.118 | 0.532 | 0.047 |
| Greedy/random, exact | 60 | 1.283 | 5.635 | 0.547 |
| Greedy/Rush, near | 1,014 | 0.085 | 0.384 | 0.224 |
| Greedy/random, near | 30 | 1.196 | 5.313 | 0.737 |

Projected desired velocity radially caps each raw submitted command then multiplies by 4.5 m/s. Effective velocity applies the native acceleration and wall rules from each saved incoming keeper state. At near matches, initial velocity can differ. Greedy and Rush supply different labels, although their projected separation is much smaller than the random-controller disagreement. These data do not contain an optimal label for any of those states.

For each of nine authenticated historical IQL endpoints (three M4, six R5a), evaluate all four demonstrated first commands on the 60 common validation resets. Save minimum target-Q, detached native advantage weights, learned deterministic command, distance to every label and to the four-label mean. For the three full-pool R5a fits, greedy received the highest Q on 29, 28 and 31 of the 60 starts. Random ranked highest on 3, 4 and 0. The deterministic actor was closest to random on 9, 6 and 9 starts. Mean distance from the four-label centroid was 0.291, 0.237 and 0.293. The recorded returns follow four different demonstrators thereafter. Only the separate branch experiment assesses first-command ranking under common continuation.

Within full-pool validation possession rows, normalized effective sample sizes for the three large R5a IQL actors were 0.997, 0.997 and 0.996. Their detached-weight versus unit-weight likelihood gradients rotated by 46.5°, 9.4° and 24.0°. Flight ESS fractions were 0.926, 0.944 and 0.939 with rotations of 43.2°, 9.6° and 61.7°. These are full-partition endpoint gradients over all actor parameters including scale. Near-uniform weights can still rotate a small residual gradient. Endpoint phase-specific Bellman RMSE was 0.035–0.037 in possession and 0.268–0.282 in flight. The attached data also give empirical MC return error, Q range violations, gradient norms and weight quantiles. IQL's implicit continuation differs from the demonstrator's realized continuation.
