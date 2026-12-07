# F1B · Coordinator 05 integration checkpoint

The final comparison has four conditions. A and B train in V1, C and D in V2. A and C use the original recipe, B and D the improved recipe. **D−C on V2 IID active defense is primary.** D−A on each common deployment is secondary and changes both training environment and recipe. The reader also retains recipe, transfer, adaptation, backward retention and factorial interaction contrasts. The owner accepted whole improved training-view prefit and the V2 active-defense floor of 10 training and 2 validation episodes per opponent. These are prospective treatment and coverage requirements. [Accepted shared interface](https://github.com/assortedsphinx6/football-1v1-rl/tree/869b892b5d899cfd1c017a08e38fdb2bc75be09c) · [Machine-readable design](../../configs/final_integration_v1.json)

## Sources and custody

The branch includes the owners' commits as ancestors. Each native implementation and test remains under its owner's file ownership. The machine handoff records the exact adapter trees, raw file hashes, tested source commit and verification commands. Its host-review digest binds that tested commit. Repeating the check at a documentation-only descendant records the descendant’s own HEAD. [Handoff](../../results/final_integration/handoff.json)

| Owner | Joined interface | Evidence used at this checkpoint |
|---|---|---|
| R3 | `final_env.make_env(version, assignment=...)` | Native reset and release witnesses, private episode streams, native Gym and SB3 trajectories |
| R4 | `fixed`, `hybrid`, `terminal_witness`, `verify_prefix_pair` | Submitted public actions, incoming phase, causal release, swept contact and early terminals |
| R5 | `collect`, `freeze_views`, `prefit_rows`, `fit_offline`, `load_offline` | Saved synthetic collection and BC/IQL products, both recipe views per version, actual row draws and optimizer states |
| R2 | `training_vec_env`, `fit_online`, `read_online_fit`, `load_online` | Saved producer fixtures with real learner archives, prefit Adam, native optimizers, reset and step ledgers |
| R6 | `verify_resources`, `verify_receipt`, `verify_pairing`, registry mirror and claims | Independent raw native readback, external supervisor digest, resource and host review |
| R7 | `Execution.final_factory`, `retain_terminal`, `read_attempt_history`, `read_integrated` | Actual adapter joins, benchmark and registry ownership, comparison/readback gates |

An `Artifact` consists of a canonical relative path and the SHA-256 of its raw bytes. The caller supplies absolute custody roots. In `CustodyRoots`, the online root holds the private historical M3 archives, the offline root holds the frozen views and offline models, the heuristics root holds the fixed-policy artifacts, and the evidence root holds the signed-off index and ledgers. The optional per-cell map resolves independently staged native bundles on multiple hosts. Pass the actor name to `roots.load` when using those overrides. Historical M4 checkpoints are under `results/m4_fits`. Every native receipt is read relative to its own custody root. The checked-in fixture index contains digests and relative references. Local fixture directories are disposable and the index alone cannot restore their bytes.

The final combined run passed **181 tests** with all fixture custody roots supplied. R7 reproduced all eight R6 QA digests from saved native bytes. The two failed SAC fixtures preserve different evidence. One stopped after 11 steps with an open episode. The other completed 9 steps and one episode, then failed during its second reset. Both remain outside completed-fit counts. All twelve M3/M4 checkpoint identities passed the native loader and public-action checks. [Independent fixture catalogue](../../results/final_readiness/producer-readbacks.json) · [Device and resource handoff](../../results/final_readiness/HANDOFF.md)

## From registration to readback

1. The producer seals the native plan, code, config, ordered schedule, environment and RNG manifest. R7 independently checks collisions and binds the registration to the source and native inputs. R6 mirrors the independently supplied R7 digest. The owner releases an exact scope, then R6 checks resources, host exclusivity and the protected window before any grant. Post-claim identifiers enter through `run.final_context`. This prevents a circular dependency between the native plan and the later grant.
2. A counted factory has one independently bound sequence and one native environment. Each attempted reset consumes the next assignment before the R3 callback validates it. An SB3 auto-reset uses the same callback. The prior terminal and the next reset have separate witnesses. Training, collection, diagnostic and assessment steps have separate counters.
3. For demonstrations, each version shares one collection cursor across both recipe views. R5 reconstructs train/validation membership, coverage, submitted actions, expanded row hashes and the exact shared episodes from raw rows. R2 prefit consumes all improved training rows. Offline fitting consumes the registered sampler and view. The prospective readback checks for one common physical-start and split artifact across versions.
4. R6 reconstructs completed exposure from the actual journal, native optimizer states, policy archives, raw episodes and sampled-row witnesses. R7 matches these to the receipt, registered factorial dose, exact snapshot bytes and pre-treatment tensor identities. A final paired comparison requires all A–D receipts and matched host, block, seed domains and latent order. Online assessment-policy hashes must match the native archive at each registered diagnostic dose.
5. To reuse an LL encounter, the supervised dispatcher passes a retention callback to `_record_assignment` for each selected endpoint and LA encounter. `retain_terminal` writes a separate immutable record for each case. The independently pinned index binds those references. R4 reconstructs the terminal class, release and prefix from each raw native record, then validates pair equivalence against the bound Episode. Possession owns the release command. Rush first acts from an incoming flight observation. Early possession contact can yield a valid pair with zero flight decisions.
6. The supervisor supplies a complete claim/cell census with native receipt, usage journal, retained file references and failure when applicable. The reader separately counts begins and completions and identifies an unmatched debit or torn journal tail. A failed or repeated cell keeps its evidence and cannot supply the final balanced matrix. The saved producer-fixture replay includes a native failed attempt.

## Reproducing the checks

Use the pinned CPU Python environment with one numerical thread. Run from the joined repository root. See the machine handoff for the exact verified selections. `F1_M3_CUSTODY_ROOT` points to the primary checkout containing the private M3 archive tree. `F1_R5_MANUFACTURED_ROOT` points to the retained four-view producer fixture. `F1_FIXTURE_CUSTODY_ROOT` points to the R6 checkout holding the eight saved native attempts. Each catalogue entry resolves beneath that root. Supply all three for the full join check. A portable checkout without those inputs can still run the manufactured physics, controller, accounting and failure tests. [Saved fixture references](../../results/final_readiness/producer-readbacks.json) · [Joined tests](../../tests/test_final_join.py)

```sh
# Local sibling checkout layout. Set these absolute roots explicitly on another host.
export F1_M3_CUSTODY_ROOT="$(cd ../football-1v1-rl && pwd)"
export F1_FIXTURE_CUSTODY_ROOT="$(cd ../football-1v1-rl-r6 && pwd)"
export F1_R5_MANUFACTURED_ROOT="$F1_FIXTURE_CUSTODY_ROOT/artifacts/f1b-readback/r5"
export PYTHONPATH=src:. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
python -B -m pytest -q -p no:cacheprovider tests/test_final_join.py
python -B -m football_rl.research final-design configs/final_integration_v1.json
```

## Decisions before a pilot or final release

The compact pilot has a proposed envelope. A runnable pilot still needs pilot-specific native doses, authenticated inputs and supervisor integration. The read-only R7 audit found zero overlaps across 96 proposed physical/RNG ranges and the historical sources enumerated in its receipt. R7 issued zero reservations. R6's saved host A snapshot had 3,279,568,896 available RAM bytes, roughly 55.6 MiB above the proposed floor. Host placement requires a fresh capacity check. Host B compatibility, private-transfer consent and measured V2 throughput still affect the two-host budget. R6 estimates 3.93 hours for two equally fast hosts and 7.04 hours for one host, including its 50% margin. Those planning estimates use assumed rates and require measured V2 throughput before scheduling. Manufactured producer timers cannot establish a physical worker's throughput. [Capacity assumptions](../../results/final_readiness/capacity.json) [Namespace audit](../../results/final_integration/namespace_readback.json) · [Host A snapshot](../../results/final_readiness/host-a.json)

Coordinator 05 needs the owner's decision on pilot execution and the proposed **December 7, 2026, 10 AM America/Chicago** evidence cutoff. Any later final release requires verified capacity and a separate registered schedule, actual version-specific collection and coverage, a complete compute budget and independent QA. Scientific allocations, production views and final checkpoints remain outstanding. Standalone R2c and presentation work remain held.
