# R5 second-wave offline learning

**Use equal numbers of greedy and Rush demonstrations on common starts for the final matched V1/V2 specification. Preserve the tested within-arm sampler** — equal probability per demonstration episode, then uniform row within episode, shared by the actor and critics. The competent-only arm passed the preregistered practical screen in both methods. For a full four-behavior pool retain native uniform-row fitting. Neither actor-only replacement passed the screen. Combining a competent-only pool with uniform-row sampling would be a new design.

| Change in fresh prevention | BC IID, pp (95% interval) | IQL IID, pp (95% interval) | BC adaptive, pp | IQL adaptive, pp |
|---|---:|---:|---:|---:|
| Greedy/Rush minus four-controller mixture | +13.50 [8.17, 18.83] | +15.67 [10.67, 20.67] | +28.33 | +25.00 |
| Phase-balanced actor minus native | +2.83 [−2.00, 7.50] | −3.83 [−8.83, 1.17] | −5.33 | −5.33 |
| Uniform-episode actor minus same native control | −3.67 [−8.17, 1.00] | −5.83 [−10.00, −1.66] | −1.33 | +1.33 |

Three paired seeds, same 200 IID starts and separate 100 adaptive starts per fit. All 14,400 encounters resolved in a save, interception or goal, so active defense equalled prevention throughout. Confidence intervals condition on the three fitted pairs, fixed demonstration pool and common whole-start resamples, stratified by IID opponent. All per-seed results, endpoint counts, adaptive intervals, interception and save contrasts, and method interactions are available. [Registered protocol](PROTOCOL.md) · [All endpoints](endpoints.csv) · [Paired effects](paired.csv)

### Composition

BC prevention rose from 54.33% to 67.83% IID and 8.67% to 37.00% adaptive. IQL rose from 50.33% to 66.00% IID and 9.67% to 34.67% adaptive. All six IID effects favored greedy/Rush. BC pair effects were +15.5, +15.5 and +9.5 points. IQL pair effects were +3.0, +16.5 and +27.5. The IID gain came chiefly from interceptions, up 16.33 pp in BC and 16.83 pp in IQL. The IQL-minus-BC composition interaction was +2.17 pp [−2.00, +6.33]. The 240 common training starts and 60 common validation starts were identical. The mixed pool supplied 960 training episodes and 37,386 rows versus 480 and 17,059 for greedy/Rush. This comparison changes controller identity, action labels, visitation support and repetitions per row together.

### Actor extraction

Under 50:50 actor sampling the flight mass rose from 14.0% to 50.0% and the random demonstrator mass rose from 22.52% to 28.10%. Across three seeds, IID BC interceptions fell from 6.33% to 1.83%, while saves rose from 47.67% to 55.00%. IQL interceptions fell from 10.17% to 2.50%, with saves rising from 48.50% to 52.33%. Full-pool validation flight NLL improved from 1.673 to 1.321 for BC and 1.757 to 1.383 for IQL. Possession NLL worsened from 0.477 to 0.612 and from 0.480 to 0.613. Better imitation of flight commands did not yield consistent prevention gains. IID method interaction was −6.67 pp [−11.00, −2.33], with pair effects +2, 0 and −22. The episode-weighted IID interaction was −2.17 pp [−6.83, +2.33]. The IQL actor replacements preserved the native control’s critic row sequence and final value and critic tensors in all six cells. Full effective masses per episode and demonstrator appear in the gate files. [Validation losses by phase, support and update](validation.csv) · [Native](native-gate.json) · [Phase balanced](phase-gate.json) · [Episode weighted](episode-gate.json)

### Crossed random streams

Fresh IID prevention percentages, with actor initialization in rows and row-sampler stream in columns. IQL kept its critic initialization fixed. Each cell is one fit.

| Actor index | BC row 0 | BC row 1 | BC row 2 | IQL row 0 | IQL row 1 | IQL row 2 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 51.0 | 39.5 | 42.5 | 47.5 | 69.5 | 50.0 |
| 1 | 58.5 | 62.0 | 64.5 | 61.5 | 62.0 | 72.5 |
| 2 | 54.5 | 60.5 | 56.5 | 59.5 | 52.0 | 56.5 |

BC’s IID marginal ranges were 17.33 pp across actor initializations and 0.67 pp across row streams. IQL’s were 9.67 and 5.00 pp, with a maximum absolute additive-model residual of 11.67 pp. The full tables include adaptive prevention, interception and save rates and interaction residuals. These nine cells per method cannot estimate within-cell variation. Carry fresh paired seeds into the final comparison. [Crossed tables and residuals](comparisons.json)

### Evidence and decisions

The fit worker authenticated the 1,500-demo manifest and prospective split before each arm, checked numerical coverage, constructed every starting actor and critic before the first update, and used explicit isolation traps. All 48 endpoints completed 5,000 updates of batch 128. Across methods this gives 240,000 native minibatches, 30,720,000 native row draws and 480,000 Adam steps (240,000 actor, 120,000 value and 120,000 joint-critic). The six IQL phase/episode replacements added exactly 3,840,000 actor-only draws. Offline fitting used zero simulator calls. The single assessment used 600,255 steps. R6 charged 1,051.78 seconds to the 3,000-second offline slot. [R7 registration](r7-offline.json) · [Fit and isolation receipts](fitset.json) · [Complete run hashes](offline-receipt.json) · [R6 claim and release](scheduler-offline.json)

The saved-data diagnostics show frequent label conflicts at common starts, phase-dependent critic errors, and substantial gradient rotations even when the effective sample size is close to the full sample size. They support collecting the named greedy/Rush mix and measuring phase-specific performance. They provide no controlled estimate of expert relabeling, mirror augmentation or changing the critic objective. Those proposals need independent paired controls. [Saved-state findings](STATIC.md) · [Underlying diagnostics](static.json.gz)

For fresh V2, use version-bound state, physics, proposal/realized shot and reward hashes, the portable allow-list and submitted-action schema, an outcome-independent 80/20 split by start, fixed endpoint and explicit numerical coverage. Collect both controllers on each prospective start, balance opponent and parity, predeclare the common pair bank across fresh V1 and V2 and evaluate against independent fresh banks. Fit BC and IQL on identical version-specific transition bytes and uniform episode/within-episode rows, pair actor, critic and row-seed roles across environments, require native control parity and debit extra draws and compute. A V2 rollout of a frozen V1 actor answers a separate transfer question. V2 collection remains pending owner release.

The raw offline archive contains 48 state/optimizer checkpoints, validation diagnostics, sampling and initialization witnesses, and the assessment journal. Its SHA-256 is `6bef5e363ba6b8f4a8f0da9b7df3fe73549a74531ba0785d773815943adfc598` (156 members, 6,372,319 bytes). Extract this and the R5a archive in the checkout, then run `PYTHONPATH=src python scripts/r5b/verify.py` for read-only sampler/optimizer/control and outcome readback. All 48 fit cells are consumed. [Private offline archive](https://github.com/assortedsphinx6/football-1v1-rl/releases/tag/research-r5b-offline-evidence-v1)
