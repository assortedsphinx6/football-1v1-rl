# M3 fixed-endpoint verification · development bank

All six owner-trained checkpoints passed verification against the frozen set. The primary checkout began clean at integrated main `b16aef38ce4bdbf63138b597cc0b4fbccd8ebab3`. The package preserves the original run, set, configuration and provenance manifests. Config SHA-256 is `ad054ab63c9de8fc16b48281a61e4786447e6248c821c9b41655764d706d6644`. Set SHA-256 is `26a0eca2aed8835b25ed8221d8b001e2983af5c2217872890153b092b920f09a`.

## Fixed development endpoint

Each cell used the same 50 direct and 50 dribbling scenarios. Prevention is (saves + interceptions + misses) / resolved encounters. Conditional shot-save rate is saves / (saves + goals + misses) among resolved shots. All 6,600 development episodes resolved and there were zero misses or truncations. Normalized AUC integrates prevention against training transitions using the trapezoidal rule, then divides by 204,800. Dispersion below is sample SD over three policy seeds.

| Algorithm and seed | Prevention | Direct | Dribbling | Goals / saves / interceptions | Conditional shot-save | AUC |
|---|---:|---:|---:|---:|---:|---:|
| PPO 0 | 51% | 54% | 48% | 49 / 51 / 0 | 51.0% | .3970 |
| PPO 1 | 43% | 44% | 42% | 57 / 43 / 0 | 43.0% | .3765 |
| PPO 2 | 45% | 48% | 42% | 55 / 45 / 0 | 45.0% | .3885 |
| SAC 0 | 53% | 50% | 56% | 47 / 53 / 0 | 53.0% | .3745 |
| SAC 1 | 66% | 68% | 64% | 34 / 51 / 15 | 60.0% | .5500 |
| SAC 2 | 52% | 46% | 58% | 48 / 50 / 2 | 51.0% | .4245 |

PPO endpoint prevention averaged 46.33% ± 4.16 percentage points, SAC 57.00% ± 7.81. The paired SAC minus PPO differences were +2, +23 and +7 points (mean +10.67). Mean direct/dribbling prevention was 48.67%/44.00% for PPO and 54.67%/59.33% for SAC. Normalized AUC averaged .3873 ± .0103 for PPO and .4497 ± .0904 for SAC. Paired AUC differences were −.0225, +.1735 and +.0360.

All SAC seeds fell to 7–14% at the first post-initialization check before recovering. PPO seed 0 rose from 40% at 122,880 steps to 51% at the endpoint. PPO seeds 1 and 2 finished with two equal observations apiece. SAC seed 0 finished at its highest observed prevention, seed 2 fluctuated between 46% and 52% over its final six checks, and seed 1 fell from 75% at 143,360 to 66% at the fixed endpoint, with an intervening rebound to 73%. The fixed 100 scenarios and three seeds support descriptive comparisons. They leave convergence, statistical significance and independent generalization unresolved.

Historical stationary, random, angle-aware, rush and greedy prevention on these same IDs was 35%, 29%, 56%, 75% and 81%. Both learner means exceeded stationary and random. SAC averaged one point above angle-aware, with only seed 1 above that baseline individually. Every learned endpoint fell below rush and greedy. Historical baselines were reconciled from existing rows.

## SAC seed 1

Ten endpoint interceptions were against direct opponents and five against dribbling opponents. All 15 were labeled pre-shot with terminal keeper distance 0.70 m, occurring 1.70–2.55 simulated seconds after reset at ball x 13.51–16.46 m. On these exact IDs, SAC seed 0 conceded seven goals and saved eight shots. SAC seed 2 conceded five goals, saved eight shots and intercepted two. Thus pre-shot prevention changed the outcome category even on encounters another policy could save. The endpoint's 51 saves on 85 resolved shots gave 60% conditional shot-save, alongside 66% overall prevention.

Seed 1 already recorded two development interceptions at 40,960 transitions and nine at 61,440. It recorded 22 at 184,320 and 15 at the endpoint. Its training ledger contains 464 interceptions in 4,987 completed encounters, compared with zero for the other two SAC training runs. Shorter episodes let this seed complete more encounters at the same transition budget. The terminal records support repeated pre-shot contact. They cannot identify an exact pursuit trajectory or establish why this seed learned the behavior. The paired scenario file preserves all 15 encounters.

## Evidence checks

- Six authenticated run identities used paired streams 38101, 38102 and 38103 for policy seeds 0, 1 and 2. Checkpoint timestep counters and cumulative episode lengths independently gave 204,800 per cell, 1,228,800 total. Every training ledger ended with one open episode. PPO tails were 8, 7 and 32 steps, SAC tails 10, 55 and 25. The open tails carry zero reward and both terminal flags false.
- All training IDs matched independent seeded integer draws, including order. Across algorithms, matched prefixes contained 4,550, 4,583 and 4,597 IDs. Within-run repeats and cross-stream overlaps were both zero in these observations. All 15 pairwise comparisons matched the set manifest. Every development pass contained the 100 expected IDs in order. Banks, opponent parity, episode lengths, rewards, terminal flags and shot flags reconciled.
- Recomputed all overall and opponent-specific metrics at all 11 checkpoints from ledger rows. Six run-manifest hashes, six original ledger hashes, six checkpoint hashes, the provenance hash and all frozen source hashes matched. The current Python version (3.11.4) and all 11 declared pins matched provenance. Pip reported no broken requirements.
- Independently reloaded each checkpoint twice on CPU, verified its model, policy, buffer, seed, step counter, finite parameter digest and Adam counters, and compared exact deterministic bounded actions on 128 static observation vectors per run. The probes used no simulator. The owner-run manifests separately record original-versus-reload parity on 56 actions per cell except SAC seed 1, which recorded 42. Historical per-step actions and pre/post evaluation RNG checks are supported by the frozen source and recorded audits. The ledgers do not contain a full action or RNG trace for independent replay.
- PPO completed 8,000 shared actor/value Adam steps and 1,000 epochs per seed. SAC completed 204,288 steps each for actor, twin critic and temperature per seed. All interval counters reconciled. For seeds 0/1/2, PPO training times were 96.21/83.07/88.15 s, development times 10.55/9.01/9.28 s, throughput 2,129/2,465/2,323 transitions/s. SAC training times were 782.55/694.23/720.64 s, development times 13.06/10.26/11.06 s, throughput 262/295/284 transitions/s.
- Clocks reconcile arithmetically to the interval records and throughput. Wall time, launch procedure and thread count are historical metadata. The separate training log is empty. No protocol deviation was detected in the inspectable evidence. Verification performed zero learner updates, generated zero episodes and accessed zero reserved scenarios.

## Reproduction and files

From the primary repository root, with the original official-01 binaries and ledgers present, run:

```sh
.venv/bin/python -m pip --no-cache-dir check
MPLCONFIGDIR="$PWD/artifacts/mpl" .venv/bin/python results/m3_official/verify.py
```

Each run directory contains its original run.json and a losslessly compressed episodes.csv.gz. The set, provenance and configuration JSON files describe the inputs. runs.csv indexes binary checkpoint paths and digests, episode counts, optimizer work and clocks. curves.csv contains every learner/seed/checkpoint/opponent cell, curves_mean_sd.csv summarizes across seeds, endpoints.csv includes normalized AUC, and paired_sac_minus_ppo.csv contains the within-seed contrasts. historical_heuristics.csv and sac_s1_interceptions.csv support the two diagnostic comparisons. learning_curves.pdf and endpoint_comparison.pdf are vector figures.

Proposed owner tracker update: record the verified six-cell training and development handoff. Reserved IID and adaptive evaluation awaits separate Master Coordinator and owner approval.
