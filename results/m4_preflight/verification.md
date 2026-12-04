# M4 Phase B preflight

**Conditional GO for the 300-episode collection, pending independent review and separate owner authorization.** Decide on the six fits after reconciling the frozen official dataset and its coverage report. The smoke establishes that the export and optimization paths work under the recorded conditions. It provides no estimate of goalkeeper performance or of future coverage.

## Configuration and provenance

Local and remote main matched M3 closure `615b96c9e4b75461eeb52b90728ebf2f0b1f9fe7` before branching. The smoke source commit on `phase-m4-offline-preflight` was `e23be31b520a13bc506f70a934a3184b4463fead`. The published code adds a read-only verification command after the runs. Shared simulator, prior evidence, governance files and main retain their original contents.

The [frozen candidate](../../configs/m4_offline.json) is `m4-mixed-paired-v1`, SHA-256 `6d2b9ac15ff98226d3d4d685ab5e4d7e7e7b4ec34986575d8111093fd7a55e9a`. It authenticates the unchanged M3 pitch and interfaces through config digest `ad054ab63c9de8fc16b48281a61e4786447e6248c821c9b41655764d706d6644`. The pre-final project already proposed mixed demonstrations, a 300-episode budget and possible pairing. The exact allocations, streams, thresholds, likelihood and update rules come from the December 4 Phase A decision. [Pre-final governance record](https://github.com/assortedsphinx6/football-1v1-rl/blob/a07c8e0f7a2e4e0bb42fcafe979288eca29450bc/TODO.md)

The executable allocation uses 30 common and 30 extra IDs per opponent. All four behaviors run on each common initial state. Extra IDs use greedy. A uniform draw of the parity-specific integer index uses PCG64 48101, rejects excluded and previously drawn IDs, and respects the four-cell order. Per-ID random behavior uses 48102. Within each cell, a separate PCG64 stream 48103 assigns 24 IDs to train and six to validation. A synthetic schedule test verifies all 16 behavior/opponent/split counts, 96/24 grouped IDs and 240/60 episodes. Run-scoped choices for Phase B were smoke scenario seed 48104, synthetic fixture seed 48105 and synthetic actor seed 908. The historical behaviors retain their shared implementations.

The candidate uses CPU and one Torch thread, existing normalized observations and the approved shared 14–32–32–2 censored Gaussian actor. Paired official actor seeds are 0/1/2. Row and critic/value streams are respectively 48200 and 48300 plus seed. Each fit has a fixed 5,000 batches of 128 with replacement. The actor, value and joint twin-Q Adam optimizers use 0.0003, betas 0.9/0.999, epsilon 1e−8 and zero weight decay. The twin Q and value MLPs have 64 × 64 hidden layers. Gamma is 0.99, expectile 0.8, exponential multiplier 3, weight cap 100 and Polyak coefficient 0.005. Diagnostic measurements occur at initialization and each 500 updates. Only the fixed final model is saved.

## Empirical wiring smoke

Exactly eight train-bank resets and 276 steps were observed. Policy labels in the table use the existing factory names. Counts beside outcomes are transitions.

| Training ID | Opponent | Greedy | Rush | Angle | Random |
|---|---|---:|---:|---:|---:|
| 88913462 | Direct | Save, 35 | Save, 35 | Goal, 45 | Goal, 45 |
| 289542831 | Dribbling | Save, 26 | Save, 26 | Goal, 32 | Goal, 32 |

An independent wrapper captured the actual submitted action and the simulator response on every call. All 276 observations, commands, rewards, next observations and both flags matched the saved arrays. Episode order, grouped starts, transition continuity, normalized clocks, sparse rewards, terminal observations, codes, dtypes, shapes and bounds passed. All eight episodes resolved. The smoke yielded four saves, four goals and zero interceptions, misses or truncations. Timeout masks and preserved final observations were exercised with synthetic fixtures.

Greedy and rush each account for 61/276 rows (22.10%). Angle and random each account for 77/276 (27.90%). Every behavior accounts for two of eight episodes. There are 228 pre-shot and 48 flight observations, with 28 direct and 20 dribbling flight rows. Both component boundary masses are zero on both sides in these eight encounters. In float64, 96 submitted float32 commands have radial norm above one, including 20 above 1.000001. This strict statistic includes near-unit roundoff. The export retains pre-actuator components. The per-stratum quantiles, phase counts and physical keeper-position histograms are in the [collection receipt](collection.json).

The collector inspected 299 source records, including the retained checkout, completed and partial episode ledgers, available independent capacity/GAE lists and enumerated M2 test fixtures. It excluded 20,364 distinct IDs in the eligible training range, with zero smoke collisions. The published exclusion snapshot adds both smoke IDs, for 20,366. Duplicate copies of an ID contribute one exclusion. Some historical checker and pytest records retain bank counts without per-encounter IDs. Disjointness is verifiable against the enumerated inventory. Reading historical ledger metadata required no evaluation-bank rollouts. [Source inventory](historical_sources.json.gz) · [Official exclusion snapshot](excluded_ids.json.gz)

The local manifest digest is `7c27c1c1ad929419195486e95df1810066009cc42a984a3649a7e1838c8bcdc2`. Transition NPZ SHA-256 is `4792eca2983123a98bccfbb3d7c87a96b2b72ba783497bc2f11d7ebce0cb55a7`. The receipt records the episode index, partition, submitted-action bytes, terminal observations, code and collection plan digests. The eight encounters belong exclusively to the smoke partition. The official coverage thresholds were inapplicable and no learner consumed these rows.

## Mathematical checks and synthetic optimization

| Fixture | Result |
|---|---|
| Expectile residuals +2 and −2 | 3.20000005 and 0.80000001 |
| Minimum target Q at (0.4, 0.7) | 0.4 |
| Goal / zero-reward timeout with next value 0.5 | −1 / 0.495000005 |
| Advantages 0 and 2 | Weights 1 and 100 |
| Target 2, new critic 4 | 2.01 |
| Standard-normal log mass at either exact boundary | −1.841021645009264 |
| Log density at zero / nearest float32 interior neighbor of +1 | −0.918938533204673 / −1.418938473600030 |
| Means ±10,000 and scale 0.05 at the opposite bound | Finite log mass within independent normal-tail bounds, finite mean and scale gradients |

The tests distinguish both nearest interior neighbors from their boundary atoms. The implementation computes the log-CDF with Torch and its negative-tail derivative using the scaled complementary error function. The two learned scales initialize at 0.3 and stay in [0.05, 1]. Tests verify independent critics, exact target copies, identical actor tensors for each paired official initialization, detached actor weights and Bellman targets, updated-value use and exclusive gradient ownership. Q receives the recorded minibatch actions during fitting. The arithmetic ordering fixture uses backward passes and an explicit value perturbation without an Adam update.

The synthetic fixture contains 383 rows (288 train, 95 validation). Four fits consumed 100 batches each. The two repeats of each learner produced byte-identical checkpoints, model states, diagnostic logs and predictions. Reload reproduced all 383 deterministic actions on every fit. Input and partition hashes matched before and after. The read-only verifier independently regenerated the fixture and all 12,800 sampled training row indices per run and inspected the stored Adam tensor counters.

| Learner | Optimizer seconds, repeats 1 / 2 | Whole-fit seconds, repeats 1 / 2 | Observed Adam steps per fit |
|---|---:|---:|---|
| BC | 0.151390 / 0.133298 | 1.007705 / 0.165998 | 100 actor |
| IQL | 0.333876 / 0.337663 | 0.403251 / 0.401085 | 100 each for value, actor, joint twin-critic |

All four fits shared starting actor digest `8c3ff987ca2abacdbf1bd8b94b79c4cf54f265b764f32bfc3f0bed65fb3dff1a` and row-stream digest `fe89a7cd2376fd99f5ed153518f32748556eb5a8d96ffdbb69027ed0dfb50c70`. Checks covered finite gradients on each updated tensor, finite parameters and bounded predictions. Fifteen traps covered construction, reset, step, scenario generation, both Gymnasium make entry points and imported rollout/training helpers. Every trap recorded zero calls throughout fitting, diagnostic calculations, saving and reload. Fresh-directory tests cover overwrite refusal. [Synthetic run receipts and hashes](synthetic.json)

The six-run projection is **146.72 optimizer seconds** for 30,000 batches and 3.84 million sampled rows, using the slower measured time per method × 50 × three seeds × the prescribed 2× margin. Scaling whole-fit wall times by the same rule gives about 423 seconds, including repeated startup overhead. Both are projections. Actual full-partition diagnostics, collection, I/O, review and notebook work will have different costs. Preserve the Phase A independent review window before the results freeze.

## Regression and limits

The final guarded integrated run collected 144 tests. **111 passed, 33 skipped, zero failed**, including all 29 new tests passing. Of 115 historical cases, 82 passed. Thirteen skipped at an online-learning entry point, 19 at a bank-encounter entry point and one at historical evaluation. The harness counted 178 unbanked scenario constructions for historical regression fixtures. One existing Gymnasium warning concerned running its checker on the `PotentialReward` wrapper. The unrestricted historical suite remains unverified on this branch. [Per-test skip ledger](regression-verified.json)

The first guarded attempt recorded 110 passes, 33 skips and one failure. The regression wrapper obscured the `seed` parameter in Gymnasium’s signature inspection. Preserving the original signature fixed the checker. This change affected the guard only and preceded both smokes. [First attempt](regression.json)

Python 3.11.4 imported the local source. All 11 direct project, demo and build pins matched, including Torch 2.9.1 and NumPy 2.2.6. Pip reported no broken requirements. The optimizer diagnostics are engineering evidence from synthetic data. Two paired empirical scenarios cannot establish coverage or policy quality. Official pre-fit checks require ten positive and ten negative training episodes and 50 flight rows per opponent, ten combined training interceptions, verified allocation and hashes, grouped splits and review of any truncation. Failure preserves the dataset and stops fitting. No automatic expansion, retry, resplit or checkpoint selection is part of the workflow.

## Reconciliation and artifacts

The read-only verifier consumes the ignored primary-checkout files in `artifacts/m4-phase-b/empirical/` and `artifacts/m4-phase-b/synthetic/`. Synthetic checkpoint paths are `bc-1/checkpoint.pt`, `bc-2/checkpoint.pt`, `iql-1/checkpoint.pt` and `iql-2/checkpoint.pt` under the latter directory. BC checkpoint SHA-256 is `ed81b31a4997f31bf9b233ac5435c7831ffb1ecd6149620f53302ac308932fa3`. IQL checkpoint SHA-256 is `9c599d433ab353f2afae051407f4eac5e29dd58ee81957524c3c0d5952a660f0`. Large or raw training inputs and binaries stay local.

Executed from the primary repository with its pinned virtual environment. The empirical and synthetic commands below record consumed authorizations.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR="$PWD/artifacts/mpl"
.venv/bin/python -m pip --no-cache-dir check
.venv/bin/python -m pytest -q tests/test_offline_data.py tests/test_offline_learning.py
.venv/bin/python results/m4_preflight/preflight.py regression
.venv/bin/python results/m4_preflight/preflight.py regression --regression-report results/m4_preflight/regression-verified.json
.venv/bin/python results/m4_preflight/preflight.py empirical
.venv/bin/python results/m4_preflight/preflight.py synthetic
```

For independent local review, the following command checks the preserved evidence without collection or fitting.

```sh
.venv/bin/python results/m4_preflight/preflight.py verify
```

The collection module and learner default to help. The official collection and single-fit entry points require separate explicit invocations. Phase B used neither. No online training, official collection or optimization, development or reserved evaluation, simulator extension or M3 change occurred. The owner can record Phase B implementation and bounded verification in the tracker following independent review. Official collection, six fits and final evaluation remain separate decisions.


## Changed files

| Paths | Purpose |
|---|---|
| `configs/m4_offline.json` | Proposed frozen design and provenance |
| `src/football_rl/offline_data.py` | Scenario scheduling, split, validation, coverage, hashes and frozen loading |
| `src/football_rl/offline_collect.py` | Historical ID inventory and explicit collection through the shared environment |
| `src/football_rl/offline_learning.py` | Paired actors, BC/IQL updates, fit diagnostics, checkpoint and reload |
| `tests/test_offline_data.py`, `tests/test_offline_learning.py` | Array, mathematical, gradient, guard and overwrite fixtures |
| `results/m4_preflight/preflight.py` | Bounded harness, regression guard and read-only verifier |
| `results/m4_preflight/collection.json`, `results/m4_preflight/synthetic.json` | Empirical and synthetic receipts |
| `results/m4_preflight/excluded_ids.json.gz`, `results/m4_preflight/historical_sources.json.gz` | Portable exclusion IDs and source digests |
| `results/m4_preflight/regression.json`, `results/m4_preflight/regression-verified.json` | Initial guard failure and corrected integrated test results |
| `results/m4_preflight/verification.md` | Phase B findings, commands, limitations and decision gate |
