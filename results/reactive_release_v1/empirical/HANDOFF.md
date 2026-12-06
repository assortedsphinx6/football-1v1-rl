# Reactive Release v1 empirical handoff

**Reactive timing changed the effect of 4° shot uncertainty on the Rush-minus-Angle prevention gap by +19.92 percentage points** (paired 95% interval +14.45 to +25.39 pp). The full interval exceeds the registered +5 pp materiality reference. With fixed timing, uncertainty narrowed the Rush advantage by 12.89 pp. With reactive timing, it widened that advantage by 7.03 pp. Rush still led Angle in each cell. Earlier release reduced Rush’s absolute prevention at both noise levels.

| Release timing | Rush − Angle at 0° | Rush − Angle at 4° | Change with noise |
|---|---:|---:|---:|
| Fixed | +44.14 pp | +31.25 pp | −12.89 pp |
| Reactive | +0.78 pp | +7.81 pp | +7.03 pp |

All 256 physical IDs contribute to all four gaps. The per-ID interaction was +1 on 57 starts, zero on 193 and −1 on 6, giving 51/256 or +19.921875 pp. The registered 20,000-draw whole-ID percentile bootstrap used PCG64 seed 1900200001. With zero truncations, both truncation bounds equal the point estimate. The interval describes variation across these simulated starts with the frozen policies and physical model. [Registered estimand](../../../configs/reactive_release_v1.json) · [Exact results](summary.json)

## What changed for the attacker and keeper

Against Rush, pressure triggered on the same 188/256 starts (73.44%) at each scale. The remaining 68 releases were mandatory. All 74 starts that Rush intercepted before fixed release reached a pressure-triggered shot with reactive timing. On the other 114 triggered starts, both rules produced a shot. Comparing those same starts, pressure advanced release by a mean 0.251 s and increased release depth by 1.173 m. Against Angle and the stationary reference, every release remained mandatory.

Among the 188 triggered Rush shots, mean release depth was 11.235 m and mean time from reset was 1.446 s. The mean ball position was (13.765, −0.176) m and keeper position was (18.491, −0.114) m. Mean incoming ball velocity was (4.376, 0.000) m/s and keeper velocity was (−4.123, −0.106) m/s. These velocity components are momentum per unit mass. Across *all released* Rush shots, mean depth was 10.128 m under fixed timing (182 releases) and 11.176 m under reactive timing (256 releases). The matched 114-start comparison above avoids treating those two differently selected release groups as identical. The summary retains position, velocity, depth and time by cell and trigger status. [Cell geometry](summary.json)

At 4°, fixed Rush had 74 interceptions and 36 on-target saves. Reactive Rush had zero interceptions and 19 on-target saves. Its natural misses increased from 60 to 105 and its off-target contacts fell from 14 to zero. Angle had 15 on-target saves and 89 natural misses under either timing rule. The primary interaction decomposes into +7.81 pp from the change in the active-defense contrast and +12.11 pp from natural misses and off-target contacts. This arithmetic attributes the recorded outcomes; timing also changes the release geometry and adaptive aim.

## All registered cells

Each row contains 256 assigned starts. Active defense counts pre-release interceptions and on-target saves. Prevention additionally counts natural misses and off-target contacts. A shot-fixed goal saved is a contacted release that scores when propagated from the actual release without subsequent contact. This replay is undefined for a pre-release interception. Every on-target save here prevented a shot-fixed goal, and every off-target contact would have missed.

| Timing | Scale | Keeper | Triggered | Interceptions | On-target saves | Off-target contacts | Natural misses | Goals | Active defense | Prevention | Shot-fixed goals saved |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed | 0° | Angle | 0 | 0 | 1 | 0 | 0 | 255 | 0.39% | 0.39% | 1 |
| fixed | 0° | Ghost | 0 | 0 | 0 | 0 | 0 | 256 | 0.00% | 0.00% | 0 |
| fixed | 0° | Rush | 0 | 74 | 40 | 0 | 0 | 142 | 44.53% | 44.53% | 40 |
| fixed | 4° | Angle | 0 | 0 | 15 | 0 | 89 | 152 | 5.86% | 40.62% | 15 |
| fixed | 4° | Ghost | 0 | 0 | 0 | 0 | 85 | 171 | 0.00% | 33.20% | 0 |
| fixed | 4° | Rush | 0 | 74 | 36 | 14 | 60 | 72 | 42.97% | 71.88% | 36 |
| reactive | 0° | Angle | 0 | 0 | 1 | 0 | 0 | 255 | 0.39% | 0.39% | 1 |
| reactive | 0° | Ghost | 0 | 0 | 0 | 0 | 0 | 256 | 0.00% | 0.00% | 0 |
| reactive | 0° | Rush | 188 | 0 | 3 | 0 | 0 | 253 | 1.17% | 1.17% | 3 |
| reactive | 4° | Angle | 0 | 0 | 15 | 0 | 89 | 152 | 5.86% | 40.62% | 15 |
| reactive | 4° | Ghost | 0 | 0 | 0 | 0 | 85 | 171 | 0.00% | 33.20% | 0 |
| reactive | 4° | Rush | 188 | 0 | 19 | 0 | 105 | 132 | 7.42% | 48.44% | 19 |

The stationary, contact-disabled ghost remained visible to the adaptive aim and timing rules. It never activated pressure on these starts. Its 4° reference produced 171 goals and 85 misses with either timing. A genuinely empty goal would require defining aim and timing when the keeper is absent. This pilot evaluated the registered constant-velocity trigger and the prespecified angular sensitivity. It establishes neither an optimal release strategy nor a calibrated real-football effect.

## Execution and evidence

The clean worktree and remote branch matched authorized source `259e7a204a23d8c37f4309661058f18488974e8e`. Source bytes and configuration were compared to that Git object. Preflight verified Python 3.11.4, NumPy 2.2.6, Gymnasium 1.2.2, local package resolution, all 3,072 unique assignments, a fresh artifact directory and disjointness from 32 prior ranges and 21 individual seeds. Central 02’s published completion receipt recorded 4,608 completed encounters. A process-table check found no active bridge, SAC or reactive pilot worker. [Execution receipt and hashes](receipt.json)

One registered invocation ran on December 6, 2026 from 1:36:21 to 1:36:37 p.m. Chicago time. It completed **3,072 encounters, 256 starts and 130,405 simulator steps in 15.79 seconds** (16.09 seconds including subprocess startup). It used one numerical thread, zero retries, zero learning updates and zero truncations. The configured ceilings were 491,520 steps, 1,800 seconds and 32 MiB of terminal trace. From the registered worktree, the execution command was `python -m results.reactive_release_v1.pilot --execute-approved-pilot` with `PYTHONPATH=src:.`, bytecode disabled, and OPENBLAS, OMP, MKL and VECLIB thread limits set to one.

The 190,691-byte lossless gzip ledger expands to 2,696,217 bytes with SHA-256 `bcfc86eb614fea750307a1261ea0930bde2ffd5cd54c5ebb0d34bdc409d3b3d5`. The JSON summary is a byte copy of the registered runner output. An independent read-only verifier authenticated file hashes and reconstructed the full assignment census, step consumption, cell outcomes, trigger geometry, paired draw identities, release means, four gaps, per-ID effects and percentile interval. Run `python results/reactive_release_v1/empirical/verify.py` from the results checkout with the pinned NumPy runtime to verify the publication without running the simulator. [Encounter ledger](encounters.jsonl.gz) · [Read-only verifier](verify.py)

**Owner checklist update proposed.** Mark the single Reactive Release v1 factorial allocation consumed and the registered interaction materially positive. The receipt and full ledger support the empirical closeout.
