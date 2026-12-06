# Cross-platform QA handoff

The branch starts at Konark’s report on integrated main. It preserves the hash-sealed M4 verifier, deployment source, six checkpoints, dataset, result tables and notebook 04. The QA-only prediction fixture contains deterministic actions on the 11,433 frozen demonstration observations. Every array must hash to the prediction digest in its authenticated original run manifest. [Windows report](konark_reproduction.md) · [Owner’s December 6 checklist](https://github.com/assortedsphinx6/football-1v1-rl/blob/ffa9888e371656729f96091089d5ba4acf1524e4/TODO.md)

## Verification levels

| Command from the project environment | Checks and boundaries |
|---|---|
| `python -m football_rl.qa.m4` | Exact fit-set SHA, sealed evidence files, four files per run, dataset/configuration/partition hashes, sampler stream, fitted tensors and counters. Checks all 68,598 two-component predictions against SHA-authenticated references using the pinned Torch float32 defaults (rtol 1.3e−6, atol 1e−5). Prints the maximum absolute error and both init and prediction hash outcomes per run. Requires exact historical hashes on arm64 macOS. On other hosts the seed-paired local initializations must match each other. |
| `python -m football_rl.qa.m4 --require-original-bytes` | Additionally requires original initialization and prediction hashes on every host. `python results/m4_fits/verify.py` runs the unmodified historical verifier, including its isolation, diagnostics and optimizer checks. |
| `python -m pytest -q results/m4_final/test_static.py` | Authenticates the deployment receipt, source and every recorded input. Reads committed checkpoints, dataset and decompressed M3 ledger. Checks private aliases against the same hashes when present. Exercises the authorization rejection, two independent static loads per actor and synthetic denominator arithmetic. The original one-time deployment script still requires its private input layout. |
| `python results/m3_official/verify.py` and `python results/m3_final/verify.py` | Authenticate saved manifest and ledger bytes, recompute the original arithmetic, and compare every derived CSV field, including row order. Temporary output only. On other platforms use `--numerical` to report differences in regenerated aggregate statistics and interval bounds using the notebook 03 absolute floor of 1e−12 with zero relative allowance. This mode authenticates the complete archived CSV bytes first and requires exact figures for the other fields. For the 15 SAC interception examples it checks the exact raw-ledger projection as well as the original rendered archive bytes. The default exact-field mode remains available. The optional `--private` mode additionally requires the original artifact directories for the historical checkpoint checks. A clean clone cannot verify M3 checkpoint tensors independently. |
| `python results/m4_dataset/verify.py` and `python results/m4_final/verify.py` | Original verifiers for saved dataset integrity, recorded-action reconstruction, and saved deployment table arithmetic. These commands consume archived records. |
| `python -m football_rl.qa.m4_inventory` | Audits the 25 expanded action-sandbox members against the frozen inventory and checks exclusion IDs and the scheduled plan in memory. Add `--archive PATH` to check the original container and each consumed member as well. |

Use the [platform setup](../../README.md#reproduction-environment) for the explicitly pinned setuptools runtime, LF checkout, per-environment notebook kernel, and ignored notebook copies. The originally CRLF `results/m4_dataset/coverage.csv` and `results/m4_fits/diagnostics.csv` keep those exact bytes. The kernel override preserves the historical kernelspec metadata and notebook 04’s recorded whole-file hash. Notebook 01’s 66-test output is historical. Notebook 05 records exact JSON differences and both file digests, including machine metadata and any numerical differences. It assigns no pass threshold to calibration differences.

## M4 clean-checkout archive

The frozen collector opens `results/m2_action_sandbox.zip` before reading the exclusion snapshot. The historical archive is outside Git. An official collection creates its output directory before that open. The read-only inventory audit uses committed expanded payloads and the original per-member hashes. The original collector and scientific sources remain frozen. An authorized future collection would require its historical ZIP or a separately versioned collector. Reproduction of saved dataset, checkpoint and inference evidence does not require collection.

## IQL correction

B1 held each final IQL actor and all 9,245 training rows fixed. Changing from unit weights to detached IQL weights rotated the actor gradient by 34.2°, 76.5° and 42.5° across seeds, with ESS/N of 0.9880, 0.9885 and 0.9888. Weight concentration alone cannot predict cancellation among signed row gradients. Historical optimizer trajectories and the causes of endpoint performance differences remain unresolved. [Accepted B1 results](https://github.com/assortedsphinx6/football-1v1-rl/blob/a5a0eca886d70e7cf4ac2955f12b09e99036c721/results/m3_failure_modes/gate_b1/INTERPRETATION.md)

## Regression evidence on December 6

The QA base is `fc0a7a15ecc8e0a86e52678477d8de9df2644b9a`. The implementation and regression workflow are at `0ca7290f5ab92ed860ae15294f7f2b309034b348`. The isolated worktree is `football-1v1-rl-qa-portability`, branch `qa-cross-platform-portability`. [Implementation diff](https://github.com/assortedsphinx6/football-1v1-rl/compare/fc0a7a15ecc8e0a86e52678477d8de9df2644b9a...0ca7290f5ab92ed860ae15294f7f2b309034b348) · [Draft PR #2](https://github.com/assortedsphinx6/football-1v1-rl/pull/2)

**macOS 26.3, arm64, Python 3.11.4, fresh venv.** The documented editable install and `pip check` passed. Torch 2.9.1 CPU, NumPy 2.2.6, pandas 2.3.3, setuptools 80.9.0. The regression suite included a real `core.autocrlf=true` clone and checked the unfiltered on-disk bytes of every tracked file against its Git blob. Other regression cases cover repeated calibration writes, corrupt private and committed checkpoint aliases, and strict versus numerical table comparisons.

| Local check | Observed result |
|---|---|
| Guarded suite and M4 static deployment | 148 passed, one existing Gymnasium wrapper advisory. Separately, both M4 static tests passed. Guard counted 1,147 train, 642 development and 324 historical/synthetic scenario constructions, zero reserved attempts. |
| M4 dataset, fits and final verifiers | Each exited 0. The original fit verifier and portable verifier both matched all six initialization and prediction hashes on this host. All 68,598 two-component predictions had maximum absolute error 0. |
| M3 clean-clone comparison | Seven development and six final CSVs authenticated and matched exactly, including 132 paired scenario intervals. Both numerical invocations also passed. |
| Private M3 checks | The final verifier authenticated the original six model files and ledger. The official verifier correctly rejected the later integrated source inventory. From the original `b16aef3` source checkout with the authenticated private `official-01` directory, `--private` passed all six static model/optimizer reloads and seven tables. |
| Fresh-kernel notebooks | All seven executed to ignored copies. In order 00, 01, 02 archive, 02 online, 03, 04, 05, the code-cell counts were 6, 13, 33, 6, 7, 8 and 9, with zero error outputs. Notebook 01’s embedded suite had 147 tests at its execution commit, 34 PPO saves in 128 historical M1 encounters and 45/45 reload actions. The M2 archive’s two 4,096-transition smokes matched archived counts (54/56 reload actions for PPO/SAC). Pilots stayed disabled. |
| Calibration 05 | 524,769,769 bytes of cached public inputs. The only exact JSON difference was the Python version (accepted 3.11.14, reproduction 3.11.4). Accepted SHA-256 `e80ca5a4a818144d7786c0770bd9a245f68d178be4d1f0b25ff333271743f1ce`; ignored reproduction `74e8ed1ba77eb351ab4af3ccd48e29b738d113615b67dcc82dcf53a1a0861a94`. |
| Historical ZIP | Isolated clone, no adjacent checkout or private diagnostic archive. Calling only `offline_collect.inventory(ROOT)` raised `FileNotFoundError: results/m2_action_sandbox.zip`. The owner-held ZIP SHA-256 was `71d4209bea26682492b9a73e902c02602705d7e418caeca591f5baf09f444800`. All 25 member digests and eligible-ID counts matched, with 4,621 distinct train IDs across members. Supplying just these members in a disposable ZIP recovered the original 25 source records and all 20,366 exclusion IDs. The standalone audit independently reproduced all 300 planned rows. |

**Byte audit.** Compared with scientific checkpoint `2752761`, 162 of 165 files under `results/` are byte-identical. The only three differences are the two M3 verifier scripts and the M4 static test. Every configuration, original top-level scientific module, sealed M4 script, stored checkpoint, dataset, ledger, table, figure and manifest matches the baseline. All seven tracked notebook output sequences also match. Notebook 05’s write cell and instructions and the M2 archive’s explanatory markdown are the only notebook edits.

**Local commands.** After the environment and kernel setup in the README, the following commands reproduce the tests. The guard requires a fresh log path. Local QA used `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `PYTHONUTF8=1` and ignored Jupyter/IPython/matplotlib directories. Each notebook runs in its own fresh kernel.

```sh
python tests/m3_preflight_guard.py pytest artifacts/qa/local-guard-final.json
python -m pytest -q results/m4_final/test_static.py
python -m football_rl.qa.m4 --require-original-bytes
python -m football_rl.qa.m4_inventory --archive ../football-1v1-rl/results/m2_action_sandbox.zip
python results/m3_official/verify.py
python results/m3_final/verify.py
python results/m3_official/verify.py --numerical
python results/m3_final/verify.py --numerical
python results/m4_dataset/verify.py
python results/m4_fits/verify.py
python results/m4_final/verify.py
python -m nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=football-m1 --ExecutePreprocessor.timeout=180 --output-dir=artifacts/qa/notebooks notebooks/00_reference.ipynb notebooks/02_online_learning.ipynb notebooks/03_evaluation.ipynb notebooks/04_offline_learning.ipynb
python -m nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=football-m1 --ExecutePreprocessor.timeout=600 --output-dir=artifacts/qa/notebooks notebooks/05_data_calibration.ipynb
python -m nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=football-m1 --ExecutePreprocessor.timeout=180 --output-dir=artifacts/qa/notebooks notebooks/01_football_end_to_end.ipynb notebooks/02_m2_readiness_archive.ipynb
```

The two private M3 checks were separate. With the QA venv active, invoke the verifier from the QA branch by absolute path and pass `--private`. Run the official verifier with the working directory at the authenticated M3 source revision `b16aef38ce4bdbf63138b597cc0b4fbccd8ebab3`, with the original `artifacts/m3-official-v1/official-01` available there. The final verifier also requires the original `final-01` directory. Both use temporary derived output.

## Native Windows and remaining limits

GitHub Actions ran Windows Server 2022 x64 (build 20348), Python 3.11.9 and Torch 2.9.1+cpu, with `core.autocrlf=true` before checkout. The guarded suite and static deployment tests exited 0. Notebook 00 executed using the explicit venv interpreter and local kernel without activation. The M4 saved dataset and final table verifiers exited 0, followed by a clean tracked diff. The regression tested notebook 05’s actual final cell twice on Windows. All seven notebooks, including the full public-data calibration, were verified on macOS. Konark’s earlier Windows 11 run remains separate teammate evidence. Linux, GPU execution and official cross-platform retraining were outside this verification. [Successful Windows job and raw logs](https://github.com/assortedsphinx6/football-1v1-rl/actions/runs/47687662547/job/146202772693)

| Bounded regression at `0ca7290` | macOS arm64 | Windows x64 |
|---|---:|---:|
| Guarded tests | 148 passed, 1 advisory, 39.82 s | 148 passed, 1 advisory, 29.48 s |
| Static M4 deployment tests | 2 passed | 2 passed, 2.75 s |
| M4 checkpoints and final tensor hashes | 6/6 exact | 6/6 exact |
| Regenerated initialization / prediction hashes | 6/6 and 6/6 exact | 0/6 and 0/6 exact |
| Maximum absolute action difference over 68,598 predictions | 0 | 5.36441803e−7 |
| Original M3 CSV bytes authenticated | 13/13 | 13/13 |
| Reserved scenario attempts recorded by the guard | 0 | 0 |

**Actions by fitted model.** Windows maximum absolute errors in BC seed order were 4.76837158e−7, 5.36441803e−7 and 5.36441803e−7. IQL errors were 4.17232513e−7, 3.57627869e−7 and 4.76837158e−7. Each comparison covered 11,433 frozen rows and both action components. A regenerated initialization hash mismatch is reported as such. The numeric evidence concerns the fitted actors. It establishes neither equality of regenerated initial tensors nor reproducibility of training trajectories.

**M3 table readback.** Windows reported 14 statistically derived fields in `curves_mean_sd.csv` with maximum absolute difference 1.77635684e−15, three in `seed_outcomes.csv` at 1.42108547e−14, and one in `seed_summary.csv` at 3.46944695e−18. Each published CSV passed the independent original-byte inventory. A literal field replay remains the default. The first Windows run stopped on a one-ULP standard deviation. The second exposed a pandas decimal round-trip difference in the historical SAC example table. Its raw time string was `2.4526869435025294`; the original published rendering was `2.45268694350253`. Numerical mode now verifies the original CSV and the exact raw-ledger projection separately. An independent standard-library CSV join selected SAC-s1 development interceptions at transition 204,800, joined s0/s2 outcomes by scenario ID and emitted LF CSV with all five event decimals preserved. The 15-row SHA-256 was `fd2b8a9dff852f152936abfcb7f1e7668ddcf21b65e3f26c24fea99b8943e7b6`. Both platforms matched it. [First failed strict readback](https://github.com/assortedsphinx6/football-1v1-rl/actions/runs/47686852257/job/146200205864) · [Second failed decimal readback](https://github.com/assortedsphinx6/football-1v1-rl/actions/runs/47687290788/job/146201583410)

**Proposed owner checklist update.** Record D1–D8 implemented and validated at the evidence levels above, pending owner integration. Keep full Windows 11 end-to-end re-execution of the corrected notebooks distinct from the hosted Windows checks. Mark the historical ZIP diagnosis and inventory parity confirmed. The frozen collector still requires that archive for a future collection. Official training and reserved evaluation authorizations remain consumed.
