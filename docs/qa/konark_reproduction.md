# Independent reproduction and QA (Konark)

> **December 6 editorial update.** The Windows observations and commands below describe Konark’s original checkout. Section 4 and the final wording recommendation incorporate the accepted B1 endpoint evidence. The D7 dataset row clarifies what the committed script checks. [Original submission](https://github.com/assortedsphinx6/football-1v1-rl/blob/fc0a7a15ecc8e0a86e52678477d8de9df2644b9a/docs/qa/konark_reproduction.md) · [Correction and verification handoff](portability.md)

**Base:** integrated main `1c82861d5062ea5e2f39d749b05f37de68e16413` (also spot-checked the handoff's pinned `a9b3bf94`). **Branch:** `qa-konark-reproduction`. **Dates:** December 4–5, 2026.
**Machine:** Windows 11 Home (10.0.26300), x86-64, Intel Core Ultra 9 285H, 31.4 GB RAM, CPU only. Python 3.11.9 in a fresh `.venv`. The original evidence came from macOS on Apple Silicon (Python 3.11.4 and 3.11.14).
**Installed versions** matched every pin in `pyproject.toml`: numpy 2.2.6, gymnasium 1.2.2, torch 2.9.1+cpu, stable-baselines3 2.7.1, matplotlib 3.10.7, pytest 8.4.2, ipykernel 7.1.0, nbconvert 7.16.6, pandas 2.3.3, pillow 12.0.0. setuptools was 65.5.0 at first and 80.9.0 after defect D2.

**Scope statement:**
- No long training, no `--pilots`, and no sandbox retraining.
- No learned-policy or heuristic performance run on the final (`[920000000, 920001000)`) or held-out (`[930000000, 930000500)`) IDs. Re-simulation used the development bank and the M4 training-bank demonstration starts only.
- No tracked source, test, config, notebook or governance file was changed. One tracked file was modified by a notebook as a side effect (D4) and restored with `git checkout`.
- Only bounded smokes ran: the M1 4,096-step PPO in notebook 01 and the two 4,096-step smokes in the M2 archive notebook, both with default flags.

## 1. Results

| # | Check | Expected | Observed | Status |
|---|---|---|---|---|
| A1 | `pip install -e .[demo]` and `pip check` | Pins satisfied | 5 min 11 s, "No broken requirements" | Pass |
| B1 | `pytest -q` on a default Windows clone | All pass | **23 failed, 121 passed**: 20 failures from `environment config hash`, 3 from `setuptools expected 80.9.0, found 65.5.0` | **Fail** (D1, D2) |
| B2 | `pytest -q` after the LF re-checkout and setuptools 80.9.0 | All pass | 144 passed, 1 Gymnasium wrapper advisory, 29 s, exit 0 | Pass |
| B3 | `pytest -q` at the pinned `a9b3bf9` | 109 passed, 1 advisory | 109 passed, 1 advisory, 24 s | Pass |
| C1 | 00_reference, fresh kernel | Runs; step 88 save and step 90 goal fixtures | Exit 0, 7.9 s; all 6 code-cell outputs identical to the committed outputs | Pass |
| C2 | 01_football_end_to_end, fresh kernel | Runs; M1 smoke | Exit 0, 44.8 s; 13 code cells (details in §2) | Pass |
| C3 | 02_online_learning, 03_evaluation, 04_offline_learning | Run from evidence | Exit 0 (8.7, 7.8, 8.9 s); every text output identical to the committed outputs | Pass |
| C4 | 02_m2_readiness_archive (`RERUN_PILOTS=False`) | Runs; smokes plus archive | Exit 0, 38.4 s. Cell 18 reports "source hashes match = False" and "local files unavailable" | Pass with note (D7) |
| C5 | 05_data_calibration | Runs | Exit 0, 36.8 s. Downloads about 525 MB of public data and **overwrites the tracked `results/m2_data_calibration.json`** | Pass with defect (D4) |
| D1 | Reference fixtures | Straight save at step 88; lateral attacker beats stationary keeper at step 90; goal-first ordering | Identical notebook outputs; reference tests pass | Pass |
| D2 | M1 greedy (archived) | 36 saves + 12 interceptions / 64 | Fresh run: 16 goals, 36 saves, 12 interceptions | Pass |
| D3 | M1 PPO smoke, retrained on Windows | 34 saves / 128 | Fresh run: 94 goals, 34 saves / 128; reload matched all 45 actions. Checkpoint SHA differs (`31f49c5d…` vs `970803fc…`), as expected across platforms | Pass |
| D4 | M2 development baselines on 100 shared IDs | 35 / 29 / 81 / 75 / 56% | Archived JSON matches. **Re-simulated** with `baseline_development(pitch, 3901)`: all five summaries identical, with 0 misses and 0 truncations | Pass |
| D5 | Bank isolation over all 37 committed ledgers | Reserved IDs only in final evaluation | final_id and held_out appear only in `m3_final` and `m4_final`. Every bank label agrees with its ID range (the M1 ledger predates the ranges) | Pass |
| D6 | M4 demonstration leakage | Demo starts disjoint from earlier IDs | 120 starts, all in the train bank, 0 overlap with any committed ledger ID; all 19,594 committed train-bank IDs are in the 20,366-ID exclusion inventory | Pass |
| D7 | `results/m4_dataset/verify.py` (checks 300 saved demos and reconstructs keeper actions from stored observations) | Byte-identical witness | Exit 0, 5.7 s, identical across macOS and Windows | Pass |
| D8 | `results/m4_fits/verify.py` | Pass | **AssertionError** on `initial_actor_sha256` | **Fail** (D5) |
| D9 | `results/m4_final/verify.py` (read-only) | Tables reproduce | Exit 0 | Pass |
| D10 | `results/m4_final/test_static.py` | Pass | 1 passed, **1 failed** (`FileNotFoundError` on `artifacts/m4-mixed-paired-v1/official-fits-01/bc-s0/checkpoint.pt`) | **Fail** (D6) |
| D11 | `results/m3_official/verify.py`, `results/m3_final/verify.py` | Not run | Both need the private `artifacts/m3-official-v1/*` and rewrite tracked `results/` files | Blocked (D6) |
| D12 | README headline numbers vs result CSVs | Consistent | PPO 34.17/0, SAC 53.37/10.40, BC 58.33/12.07 and IQL 55.67/11.93 all match. IQL−BC by seed is −8.8, +4.2, −3.4: mean −2.67, SD 6.53 (recomputed by hand). Totals of 1,228,800 / 25,500 / 11,433 / 60,000 reconcile | Pass |
| D13 | Interval arithmetic in M3/M4 verifiers | Correct stratified SE | Equal-weight direct/dribbling mean with SE √(Σ s²/n)/2. Correct | Pass |

## 2. Notebook 01 differences from the committed outputs

Only these differ:
- Version banner: Python 3.11.9 vs 3.11.4, and torch `2.9.1+cpu`.
- Pitch ranges print as lists rather than tuples (stale committed output).
- The embedded pytest run reports "144 passed, 1 warning" vs the committed "66 passed" (stale).
- Timings, and the checkpoint path and SHA.

All outcome tables are identical.

## 3. Defects and recommended fixes (none implemented)

| ID | Severity | Defect | Reproduce | Recommended fix |
|---|---|---|---|---|
| D1 | **High** (any Windows user) | Provenance checks hash text files byte-for-byte. Git for Windows defaults to `core.autocrlf=true`, which converts checkouts to CRLF, so `configs/m3_official.json` and others hash differently. 20 tests fail, and `offline_data.config()` refuses to load. | Default `git clone` on Windows, then `pytest` | Add `.gitattributes` with `* text=auto eol=lf` (plus `*.npz *.pt *.gz *.png *.pdf binary`). Optionally normalize line endings before hashing text configs. Short-term note in the README: `git clone -c core.autocrlf=false …` |
| D2 | **High** (every fresh install) | `official.provenance()` requires every `pyproject` pin, including `setuptools==80.9.0` from `[build-system]`. That pin applies only to pip's isolated build, so the runtime venv keeps the bundled 65.5.0 and 3 M3 tests fail. The M1 manifest shows the owner originally had 65.5.0 too. | Follow the README exactly, then `pytest` | Add `python -m pip install setuptools==80.9.0` to the README setup, or drop `build-system` requirements from the runtime provenance check |
| D3 | Medium | The README gives macOS/Linux commands only. On Windows without activation, `.venv\Scripts\jupyter nbconvert` dispatches to whatever `jupyter-nbconvert` is first on PATH, possibly a global install, and fails with `NoSuchKernel: football-m1`. Notebooks also disagree on kernels: 00, 01 and 02-archive use `football-m1`; 02–05 use `python3`. | Run nbconvert without activating the venv | Document Windows activation (`.venv\Scripts\Activate.ps1`) or `python -m nbconvert`. Use one kernelspec across all notebooks |
| D4 | Medium | Notebook 05 writes `results/m2_data_calibration.json` (a tracked file) unconditionally, even when executed as a copy. On Windows it writes CRLF, so all 4,936 lines show as changed; numeric differences are only float last digits. It also downloads about 525 MB from GitHub into `data/` with no warning, so it fails offline. | Execute 05 into `artifacts/` | Write to `artifacts/` by default and compare against the committed JSON. Use `newline="\n"` (or `write_bytes`). State the download size and network requirement in the first markdown cell |
| D5 | Low–Medium | `results/m4_fits/verify.py` asserts bit-exact hashes of freshly initialized weights and of forward-pass predictions, which only reproduce on the original platform. The committed checkpoints themselves verify: file SHA and final model tensor hash match for all six. | Run the verifier on x86 Windows | Record the platform and treat init/prediction hashes as platform-specific. Use `allclose` against stored arrays, or skip with a clear message when `platform.machine()` differs |
| D6 | Low–Medium | Evidence is only partly re-verifiable from a clone. `m4_final/test_static.py` and `evaluate.py` load checkpoints from the private `artifacts/m4-mixed-paired-v1/…` even though byte-identical copies sit in `results/m4_fits/`. The M3 verifiers need private `artifacts/m3-official-v1/*` and overwrite tracked results. | Run them from a clean clone | Fall back to `results/m4_fits/<run>/checkpoint.pt` when the artifact path is absent. Give the M3 verifiers a read-only "compare to committed results" mode like `m4_final/verify.py` |
| D7 | Low | The M2 archive notebook reports "source hashes match = False" on current main, because the source changed after M2. Readers may mistake this for a failure. | Execute 02-archive on main | Note in markdown that it reproduces fully only at the M2 commit, or pin it to that commit |
| D8 | Low (documentation) | Status documents conflict. On main, `konark_qa_handoff.md` still says official training is unauthorized and pins `a9b3bf9`. The newer index and narrowed assignment exist only on the unmerged `docs-dec4-handoff-refresh` branch. The README links `m3_failure_mode_investigation.md`, which is absent from main. Notebook 01's committed outputs are stale (66 tests). | Read main only | Merge the docs branch or mark the main handoffs as superseded. Re-execute notebook 01 for cosmetic freshness when convenient |

No defect changes a reported number, and no validity defect was found in the physics, heuristics, bank isolation, BC/IQL objectives or interval arithmetic.

## 4. Scientific observations (independently confirmed; most already in register A29–A33 and H7)

1. **IQL weighting changed the endpoint actor gradients.** The Windows review found endpoint weights clustered near one and actor fit metrics close to BC. B1 held each final IQL actor and all 9,245 training rows fixed, comparing detached advantage weights with unit weights. ESS/N was 0.9880, 0.9885 and 0.9888, yet the gradient rotated 34.2°, 76.5° and 42.5° at seeds 0, 1 and 2. ESS measures weight concentration. Signed per-row gradients can cancel, so modest reweighting can materially change their sum. This endpoint comparison leaves the historical Adam updates and the cause of the paired prevention differences unresolved. The minimum target critic reached −1.65 against a true return bound of [−1, 1]. [Accepted B1 analysis](https://github.com/assortedsphinx6/football-1v1-rl/blob/a5a0eca886d70e7cf4ac2955f12b09e99036c721/results/m3_failure_modes/gate_b1/INTERPRETATION.md)
2. **Offline learners trail their demonstrators.** The expected mixture reaches 62.68% IID. BC is below it in 2 of 3 seeds (−9.8 and −7.0 pp; +3.7 pp for s1) and IQL in 2 of 3 (−18.6 and −10.4 pp; +7.9 pp for s1). All six are 3–30 pp below greedy alone. Disclosed as A33.
3. **The adaptive bank mostly measures interception.** Every keeper without pre-shot interceptions gets 0% adaptive prevention: stationary, random, all PPO seeds and SAC-s0. Angle gets 0.8%. At 8–12 m release and 15–25 m/s, flight time is about 0.3–0.8 s, while a keeper starting from rest covers roughly 0.4–2.3 m plus 0.7 m reach, and the aim maximizes clearance. "Generalization gap" therefore largely means "did the policy learn to intercept". Partly in H7; recommend saying this explicitly on the results slide.
4. **The three official PPO endpoints recorded zero interceptions** (0 in 3,000 IID and 1,500 adaptive encounters). Its 32–38% IID is 8–13 pp above stationary (24.6%). SAC seed spread is 41 / 72 / 47%; s1 showed the strongest interception behavior. SAC-s2 also intercepted in final evaluation. Disclosed in H1–H3 and A32.
5. **"miss" (+1) is unreachable** with the current direct/adaptive aims (targets stay inside ±3.4 m and inside the posts) and never occurs in any official ledger. It is harmless, but prevention = (saves + interceptions)/encounters in practice.

## 5. Future observation/control readiness (design only)

**Reference 47 inputs.** The native observation is `((xA,yA),(xG,yG),θ,i+3)`. Gym flattening gives 4 coordinates (with keeper x constant at 0.75), a 36-category one-hot of `θ`, and a 7-category one-hot of the shifted signed streak `i ∈ [−3, 3]`. `streak` counts consecutive same-sign keeper actions with |a| ≥ 0.8, saturating at ±3. `counter` counts steps spent at saturated streak and scales the keeper's lateral gain (1 + 0.85·counter). Both are integer actuator-momentum state, so the 47 inputs are effectively six scalars (the five informative ones `src/football_rl/reference.py` keeps, plus the constant keeper x), and the one-hot width is an encoding artifact. The enhanced environment has continuous acceleration-limited dynamics, so its equivalent is keeper velocity (observation fields 6–7). The categorical features do not transfer.

**Current 14-field observation** (scaled, in order): attacker xy, attacker v, keeper xy, keeper v, ball xy, ball v, shot flag, time/8. Before the shot, ball = attacker and ball v = attacker v, so 4 fields are duplicates. After the shot, attacker v = 0.

| Variable | Status |
|---|---|
| Positions/velocities of attacker, keeper, ball; shot flag; elapsed time | Observed |
| Opponent identity (direct/dribbling/adaptive), release distance U(8,12), pre-shot target y, shot speed before release, steering amplitude/frequency/phase, adaptive aim rule, scenario ID | Hidden: must never be exposed |
| Keeper velocity (actuator state); commanded vs realized velocity under the 8 m/s² cap | Velocity observed; previous command not observed (not needed for Markov dynamics) |

| Candidate feature | Shape / units | Derivation | Reset / masking | Leakage risk | Plausible benefit | Memory? |
|---|---|---|---|---|---|---|
| Ball−keeper relative position and velocity | 4, m and m/s | Present fields | None | None | Easier pursuit geometry for small nets | No (transform) |
| Flight goal-line crossing y and time to goal | 2, m and s | `y + vy(25−x)/vx`, `(25−x)/vx` while shot=1 | 0 plus a mask before the shot | None (ball v is observed after release) | Direct save target | No (transform) |
| Distance of ball to goal relative to release support | 1, normalized | `(25−x−8)/4`, clipped | None | Low: uses the known U(8,12) support, not the sampled value | Pre-shot urgency | No (transform) |
| Previous keeper action | 2, unitless | a_{t−1} | Zeros plus a first-step flag | None | Smoothness; commanded-vs-realized gap | **Yes** |
| Attacker heading and heading rate | 2, rad and rad/s | atan2 of v_t; finite difference of v_t and v_{t−1} | 0 plus a mask at t=0 | Low. Over 2–3 frames it partly reveals steering parameters, which is legitimate inference from observations | Forecast curved dribbles for interception | **Yes** |
| Short observation history (k=2–3 frames, or Δobs) | 14·k | Stack of past observations | Repeat the first frame plus a mask | None if strictly past | Subsumes the two rows above | **Yes** |
| Time since release | 1, s | Time at shot flag 0→1 | 0 before the shot | None | Phase timing | **Yes** (or derivable with the flag history) |

Deterministic transforms test *representation*, not information: the MLP can in principle compute them. Only history-based features add information, about steering dynamics and the commanded action.

**Smallest suggested ablation.** Keep physics, action space, reward, γ, algorithm recipe and budgets fixed. Compare the current 14-d observation against `[obs_t, obs_t − obs_{t−1}]` (28-d; zero difference plus implicit first-step semantics at reset). Use a new config ID and fresh paired seeds, and run SAC first because it is the only method that discovered interception. Use the train bank for learning and a fresh development-only ID set for every read-out. No final or held-out access until separately approved. Required tests:
- Reset clears history.
- No hidden scenario fields appear in the wrapper output.
- Seeded replay identity, and SB3/Gymnasium checker passes.
- Matched actual interactions.

This is not binding and nothing was implemented.

## 6. Exact commands (PowerShell, from the repository root)

```powershell
git clone https://github.com/assortedsphinx6/football-1v1-rl.git
git config core.autocrlf false; git rm -q --cached -r .; git reset -q --hard   # D1 workaround
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[demo]'
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pip install setuptools==80.9.0                    # D2 workaround
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name football-m1 --display-name "Football M1 (Python 3.11)"
$env:PATH="$PWD\.venv\Scripts;$env:PATH"                                        # D3 workaround
python -m nbconvert --to notebook --execute --output-dir=artifacts/qa/nb --ExecutePreprocessor.timeout=180 notebooks/<name>.ipynb
python results/m4_dataset/verify.py; python results/m4_fits/verify.py; python results/m4_final/verify.py
git checkout -- results/m2_data_calibration.json                               # undo D4 side effect
```

Logs and executed notebook copies are in the ignored `artifacts/qa/`. Scratch probe scripts (ledger audit, M2 baseline re-simulation, M4 fit hash probe) are kept locally and not committed.

## 7. Historical TODO suggestions (see the linked December 6 handoff for current status)

- [x] Independent clean-checkout reproduction: install, 144 tests, 7 notebooks, M1/M2 fixtures, bank isolation and M4 dataset replay reproduced cross-platform. No validity defect.
- [ ] Portability fixes D1–D4: `.gitattributes`, setuptools step, Windows instructions, notebook 05 output location.
- [ ] Verifier portability D5–D6: platform-tolerant init/prediction hashes; fall back to committed checkpoints.
- [ ] Merge or supersede the stale handoffs on main (D8).
- [ ] Carry forward the B1 endpoint gradient rotations when describing near-uniform IQL weights.
