# Cross-platform QA handoff

The branch starts at Konark’s report on integrated main. It preserves the signed M4 verifier, deployment source, six checkpoints, dataset, result tables and notebook 04. The QA-only prediction fixture contains deterministic actions on the 11,433 frozen demonstration observations. Every array must hash to the prediction digest in its authenticated original run manifest. [Windows report](konark_reproduction.md) · [Owner’s December 6 checklist](https://github.com/assortedsphinx6/football-1v1-rl/blob/ffa9888e371656729f96091089d5ba4acf1524e4/TODO.md)

## Verification levels

| Command from the project environment | Checks and boundaries |
|---|---|
| `python -m football_rl.qa.m4` | Exact fit-set SHA, sealed evidence files, four files per run, dataset/configuration/partition hashes, sampler stream, fitted tensors and counters. Checks all 68,598 two-component predictions against SHA-authenticated references using the pinned Torch float32 defaults (rtol 1.3e−6, atol 1e−5). Prints the maximum absolute error and both init and prediction hash outcomes per run. Requires exact historical hashes on arm64 macOS. On other hosts the seed-paired local initializations must match each other. |
| `python -m football_rl.qa.m4 --require-original-bytes` | Additionally requires original initialization and prediction hashes on every host. `python results/m4_fits/verify.py` runs the unmodified historical verifier, including its isolation, diagnostics and optimizer checks. |
| `python -m pytest -q results/m4_final/test_static.py` | Authenticates the deployment receipt, source and every recorded input. Reads committed checkpoints, dataset and decompressed M3 ledger. Checks private aliases against the same hashes when present. Exercises the authorization rejection, two independent static loads per actor and synthetic denominator arithmetic. The original one-time deployment script still requires its private input layout. |
| `python results/m3_official/verify.py` and `python results/m3_final/verify.py` | Authenticate saved manifest and ledger bytes, recompute the original arithmetic, and compare every derived CSV field, including row order. Temporary output only. The optional `--private` mode additionally requires the original artifact directories for the historical checkpoint checks. A clean clone cannot verify M3 checkpoint tensors independently. |
| `python results/m4_dataset/verify.py` and `python results/m4_final/verify.py` | Original verifiers for saved dataset integrity, recorded-action reconstruction, and saved deployment table arithmetic. These commands consume archived records. |
| `python -m football_rl.qa.m4_inventory` | Audits the 25 expanded action-sandbox members against the frozen inventory and checks exclusion IDs and the scheduled plan in memory. Add `--archive PATH` to check the original container and each consumed member as well. |

Use the [platform setup](../../README.md#reproduction-environment) for the explicitly pinned setuptools runtime, LF checkout, per-environment notebook kernel, and ignored notebook copies. The originally CRLF `results/m4_dataset/coverage.csv` and `results/m4_fits/diagnostics.csv` keep those exact bytes. The kernel override preserves the historical kernelspec metadata on signed notebooks. Notebook 01’s 66-test output is historical. Notebook 05 records exact JSON differences and both file digests, including machine metadata and any numerical differences. It assigns no pass threshold to calibration differences.

## M4 clean-checkout archive

The frozen collector opens `results/m2_action_sandbox.zip` before reading the exclusion snapshot. The historical archive is outside Git. An official collection creates its output directory before that open. The read-only inventory audit uses committed expanded payloads and the original per-member hashes. The original collector and scientific sources remain frozen. An authorized future collection would require its historical ZIP or a separately versioned collector. Reproduction of saved dataset, checkpoint and inference evidence does not require collection.

## IQL correction

B1 held each final IQL actor and all 9,245 training rows fixed. Changing from unit weights to detached IQL weights rotated the actor gradient by 34.2°, 76.5° and 42.5° across seeds, with ESS/N of 0.9880, 0.9885 and 0.9888. Weight concentration alone cannot predict cancellation among signed row gradients. Historical optimizer trajectories and the causes of endpoint performance differences remain unresolved. [Accepted B1 results](https://github.com/assortedsphinx6/football-1v1-rl/blob/a5a0eca886d70e7cf4ac2955f12b09e99036c721/results/m3_failure_modes/gate_b1/INTERPRETATION.md)
