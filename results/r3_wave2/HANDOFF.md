# Second-wave R3 strategic environment closure

**Recommend a straight attacker with actual-keeper adaptive aim, 4° shot uncertainty and a balanced fixed/pressure-reactive timing mixture for the next fresh training benchmark.** Keep the risk-aware attacker as a fixed-timing held-out opponent. The evidence for observing the keeper is strong against Rush. Pressure changes the value of rushing for an interception, and risk-aware aim provides a separate scoring stress case. [V2 candidate and four-method benchmark](V2.md)

## Scientific results

| Primary contrast against Rush | Result, pp | Paired 95% interval | Physical starts |
|---|---:|---:|---:|
| Geometry-only nominal minus actual-keeper aim, goals | −19.53 | [−24.61, −14.84] | 256 |
| Risk-aware minus static-clearance aim at 4°, goals | +3.32 | [+0.20, +6.84] | 64 |
| Reactive minus fixed change in A4−A2 goal incidence at 0° | −0.78 | [−7.03, +5.47] | 128 |

**Geometry.** Both rules produced 65 Rush interceptions and 191 releases. They disagreed on 156 of the 191 targets. Actual-keeper aim scored 146 times and nominal-keeper aim scored 96 times. Fifty starts scored only under actual-keeper aim and 206 had equal outcomes. The frequency of shooting left was similar (96/191 versus 90/191) despite the large assignment-level difference in choices. Greedy's goal count was equal, and four learned keepers conceded every assignment in both arms. This comparison isolates the information substitution at the release rule in this model. It does not identify human intentions or a keeper-independent advantage across arbitrary policies. [All eight keepers, aim histograms, release depth, time and motion](CELLS.md)

**Risk.** Against Rush, risk-aware aim raised goals from 106 to 123 out of 512. Untouched natural misses fell from 90 to 41, while on-target saves rose from 74 to 108. Against Angle, goals rose from 317 to 351, natural misses fell from 175 to four, and on-target saves rose from 20 to 157. The nested eight draws yield more information about execution error on each start; the bootstrap has 64 independent physical-start units. For risk-selected shots against Rush, the model predicted 40.9% contact and observed 46.1%. Against Angle it predicted 11.2% and observed 30.7%. Goal probabilities against Angle were correspondingly overconfident (87.6% forecast, 68.6% observed). This is evidence of a scoring benefit under the stipulated noise law and a systematic error in the momentum-based keeper forecast. [Forecast probabilities, observed frequencies, Brier scores and outcome decomposition](CELLS.md)

**Steering and release.** Rush conceded 63/128 under A2 and 70/128 under A4 with fixed release, versus 121/128 and 127/128 with reactive release. Seven IDs had a positive interaction, eight negative and 113 zero. The interval spans effects beyond 5 pp in either direction. For Rush, 84/128 assignments baited in every cell. A2 switched 84 times and A4 switched 40 at either timing. Twelve reactive A4 releases occurred during bait, but none displaced a switch that occurred on its matched fixed trajectory. Matched switch losses were zero for the other two keepers as well. Angle had no pressure releases. Original SAC seed 1 triggered 66/128 under A2 and 72/128 under A4. Its interaction was +3.12 pp [−0.78,+7.81], a single mechanistic case. The earlier direct-aim Section 8 estimate (−1 pp, [−3,+1]) and these adaptive-aim results answer different questions. [Intent-to-treat counts and paired censoring](CELLS.md) · [Section 8 source and attribution](https://github.com/assortedsphinx6/football-1v1-rl/blob/84c8f5b08bfc99b9e96968917ba9ba8c83c54434/results/r4/section8/README.md)

**Angular dispersion.** The forward law has a closed-form endpoint CDF and goal-mouth probability. At 4°, straight-on central 95% width increased from 2.18 m at 8 m depth to 3.81 m at 14 m. At 25° bearing the corresponding widths were 2.66 m and 4.66 m. Deterministic numerical integration agreed within 0.000031 in probability across 2,172 earlier known-intention release records. Available human endpoints do not separately identify target choice and execution error. Actual intended angular-error calibration is closed as data-limited on these sources. [Derivation, data limitations and numerical fixtures](UNCERTAINTY.md)

## Execution, stop and saved-ledger reconciliation

The prospective source was **7b9f01436d455f8b40e245c001a6b55d31a02447**, based on integrated main 73c4455. It uses the accepted R7 kernel, R4 steering, original pitch and six native M3 checkpoint ZIPs. The driver used official deterministic actions; the six checkpoint and in-memory parameter digests are in the registration and entry receipt. Local testing passed 54 R3/R7 parity and validation tests, and R7 independently ran the 26 actual-driver checks. R7 sealed the source, allow-list, per-cell ceilings, seeds and checkpoint identities under SHA-256 **04e42a917bc5637b53d7ae22213a9ec0789f4a82bba3b7e39a7f4d54434c0378**. R6 verified that seal and granted a single 600-second foreground slot. [Source and registration](https://github.com/assortedsphinx6/football-1v1-rl/blob/7b9f01436d455f8b40e245c001a6b55d31a02447/results/r3_wave2/PROTOCOL.md) · [Allow-list](allowlist.json) · [Mechanical validation](validation.json) · [R7 receipt](evidence/r7.json)

| Study | Encounters | Actual transitions | Transition ceiling |
|---|---:|---:|---:|
| Geometry-only | 4,096 | 170,408 | 655,360 |
| Risk-aware | 2,048 | 89,304 | 327,680 |
| Steering × timing | 1,536 | 63,853 | 245,760 |
| **Total** | **7,680** | **323,565** | **1,228,800** |

**The native run failed during summary serialization. Offline readback reconciled all three studies.** R6 recorded exit code 1 after 71.725773 s. The worker recorded 68.714391 s, 7,680 resets and 7,680 completed ledger rows. Collection, native analysis, final actor-identity assertion and aggregate step checks preceded the summary write. The JSON encoder stopped at the first NumPy int64 target count and left a 589-byte partial file. The native completion receipt and its post-run hash map were never written. The raw archive retains every attempted assignment, the complete outcome ledgers, native entry and stop, partial summary and R6/R7 receipts. File hashes in the packaging inventory were computed after the stop. The deployment used zero fits and zero retries. [Stop](evidence/stopped.json) · [Partial summary](evidence/native-summary.partial) · [R6 release](evidence/r6-release.json) · [Evidence and post-stop hashes](evidence)

The offline reconstruction applied the sealed analysis to those ledgers and converted NumPy scalars to their native JSON values. Its output starts with the exact bytes of the native partial summary. A separate NumPy/standard-library verifier checked each row and attempt in order, regenerated all physical latents and the balanced geometry allow-list, verified input and checkpoint identity records, paired prefixes and decisions, release targets/noise, actual counterfactual flight endings, condition counts, forecast means and Brier scores, censoring and all **87** paired estimates and intervals. The verifier reads saved data without constructing actors or a simulator. Recorded pre-release digests establish matching state/action histories. They do not contain an independently replayable per-frame trajectory. The readback recovers scientific outcomes from the saved encounters while retaining the failed native disposition. [Reconstructed summary](evidence/summary.json) · [Independent readback](evidence/readback.json)

From the result checkout, reproduce the full independent readback using the pinned NumPy environment. To reproduce the serialization reconciliation, include the project's regular Python dependencies. The latter command imports the registered analysis and uses only saved bytes.

```sh
python -B results/r3_wave2/verify.py
PYTHONPATH=src python -B results/r3_wave2/reconcile.py | cmp - results/r3_wave2/evidence/summary.json
```

**Owner checklist proposal.** Record all three scientific allocations as spent, the R6 invocation as failed and the saved-ledger results as verified. Close the analytic derivation and the available-data calibration question. Carry the candidate, original-versus-final controls and held-out risk-aware stress test to R2/R5/R7 for separate benchmark registration. Future training, exact new IDs and compute allocation remain prospective.
