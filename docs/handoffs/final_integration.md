# Final integration handoff · December 6, 2026

**Decision requested.** Review one draft against `main`. The default package remains the M0–M4 environment. The [evidence index](../EVIDENCE.md) binds each later investigation to its exact tree, so a reader can inspect the configuration, implementation, dependency pins and model identities that produced each result.

## Integration architecture

The separate integration worktree started at the verified remote main `1c82861d5062ea5e2f39d749b05f37de68e16413`. Its first change was a fast-forward to PR #2’s reviewed head `32caee24565ff5152eae47e64d6c7dada22cabde`. All five commits, beginning with Konark’s Windows report, retain their original ancestry. Their changes protect checkout bytes, redirect calibration output to scratch space, adapt static deployment tests, authenticate M3 evidence before numerical comparison and add a portable M4 inference witness. The strict historical M4 verifier remains available. The existing Windows workflow runs on the QA branch and excludes documentation-only changes.

The integration layer adds navigation, a Git-object audit and this handoff. Research branches keep their incompatible environments and their historical launch and dependency records. A full clone with the retained refs can resolve the whole trees, including models and ledgers tracked only on those branches. A single shallow checkout or source ZIP cannot provide that history. Retain the accepted research refs and the owner’s artifact store. A link pins identity, while a retained ref and backup provide custody.

## Scientific preservation audit

The accepted root tree at `27527610ce9f31cf62d5ba95ccd2f526e74a1114` is `3ec68f974665be768d20587c543038d6204f12b1`. Git’s full object integrity check passed. Against that baseline, 162/165 files under `results/` match byte-for-byte. The three differences are the two M3 verifier scripts and the static M4 test from PR #2. All baseline scientific package modules, config files, runtime declaration, ledgers, fits, figures and manifests match. QA added a package under `football_rl.qa` and a test-only prediction witness. Five of seven notebook files match in full. The other two have the accepted QA changes to instructions or output location. All seven saved code-cell output sequences match. Notebook 04’s whole-file SHA-256 is `526a2457ade88724c677f7d207efb65693def134d29217bc44d1979da5c55e5a`. Its receipt hashes the **decompressed** M3 and M4 episode streams. The integration audit also compares both compressed files to the original Git blobs.

## Verification receipts

Local checks used the QA worktree’s pinned Python 3.11.4 environment on macOS arm64 with Torch 2.9.1 and NumPy 2.2.6. Package imports for integration checks used this worktree’s `src`. Scientific-subtree readbacks used each study’s accepted code. Numerical thread counts were limited to one. Only archived inputs, saved-output arithmetic, static inference and bounded regression fixtures were used.

| Check | Observed result |
|---|---|
| `python docs/qa/verify_evidence.py` | All 12 checkpoints resolved. The audit compared 209 original files to frozen or reviewed QA bytes, checked notebook 04’s authenticated inputs, and matched D1 recovery/C3/hybrid/learned-accuracy publication lists (27/23/30/9 digests). All 137 hybrid ZIP members, both feint implementation seals and the owner’s six-member archive passed. |
| M3 clean-checkout verifiers | Both scripts under `results/{m3_official,m3_final}/verify.py` checked 7 + 6 archived CSVs. Strict and `--numerical` modes passed. All 15 SAC example rows matched the original raw-ledger projection. |
| M4 clean-checkout verifiers | `python results/m4_dataset/verify.py`, `python results/m4_fits/verify.py` and `python results/m4_final/verify.py` exited 0. Portable and `--require-original-bytes` M4 checks matched six initializations, six checkpoints, fitted tensors and all 68,598 saved-row predictions with maximum absolute error 0. |
| Static regression | `python -m pytest -q tests/test_qa_portability.py results/m4_final/test_static.py` passed all six checks, including a CRLF-configured clone, corruption detection and synthetic denominators. |
| D1, C3 and hybrid custody | Rehashed all 83 D1 original and 72 recovery raw files and all 1,066 C3 raw files against their published inventories. The D1 fresh reader reproduced the published JSON byte-for-byte with five ledgers. The hybrid ZIP covers all 137 scientific/runtime members of the 138-file inventory, whose remaining item is the font cache. |
| Stochastic accuracy, learned robustness and release | Each pinned `empirical/verify.py` exited 0. Reconciled 4,608 encounters / 24 cells / 6 contrasts, 4,608 / 54 / 15 (2,304 paired pre-release histories), and 3,072 / 12 / the timing interaction, respectively. |
| Owner feint | Extracted the sealed tarball to a fresh temporary directory. The owner's `verify --stage section-7` command verified 6,000 assignments, 237,314 recorded transitions and the complete summary under the replacement seal. |
| Cross-platform evidence | PR #2 reports 148 guarded tests plus two static tests on each of macOS and hosted Windows Server 2022, with zero reserved attempts. Windows’ original CSV and checkpoint bytes matched. Fitted predictions agreed numerically, and 18 derived M3 statistics differed by up to 1.42 × 10⁻¹⁴. Those are prior platform receipts. This integration ran the local static subset. [Platform details](../qa/portability.md) |

The pinned handoffs retain historical collection and training commands for provenance. The current review commands appear separately in the [evidence guide](../EVIDENCE.md#reproduce-a-saved-result). A relative link to Coordinator 01’s retirement file in the immutable register is stale. The original document resolves at the [archived handoff commit](https://github.com/assortedsphinx6/football-1v1-rl/blob/99bf46d87b6146e164f84b695f88890fbfa66346/docs/handoffs/master_coordinator_01_retirement.md).

## Archive custody and remaining limits

| Owner-held input | Purpose and check |
|---|---|
| M3 `artifacts/m3-official-v1/{official-01,final-01}` | All six original model ZIPs matched the per-run SHA-256 in the committed `results/m3_official/runs.csv`. The clean clone provides summaries and compressed ledgers. The QA handoff gives the historical source checkout and private layout for model/optimizer reload. Intermediate official policies and replay buffers were unavailable in the inspected archives. The empty training log limits wall-clock reconstruction. |
| `results/m2_action_sandbox.zip` in the owner’s original checkout | Historical M4 collector dependency. Container SHA-256 `71d4209bea26682492b9a73e902c02602705d7e418caeca591f5baf09f444800`. The inventory verifier with `--archive` matched 25 members, 4,621 distinct eligible member IDs, 20,366 exclusions and the 300-row plan. The committed expanded members support the inventory check without collection. Restrict any future collector repair to a separately authorized version. |
| D1 and C3 raw worktree directories | D1 uses `artifacts/d1-temperature-v1` and `artifacts/d1-seed103-recovery-v1` for original and recovery snapshots, minibatches and ledgers. C3 uses `artifacts/c3-exploration-v1` for raw trajectories and initialized fixtures. The central C1/C2 studies retain their diagnostic and assessment artifacts under `artifacts/c1-aim-rules-v2` and `artifacts/c2-deployment-v1`. Keep the original stopped C1 directory too. The D1 seed-102 fresh intervention and terminal isolation remain unresolved. |
| Private backup ZIPs | Container SHA-256 and all member CRCs checked in this review. See the exact digests below. Gate A separately records alias/restore mappings, retained raw inputs and unavailable intermediate histories. [Gate A custody inventory](https://github.com/assortedsphinx6/football-1v1-rl/blob/1dc8913a413fbc203ad5f72c272fde21a6582b2a/results/m3_failure_modes/HANDOFF.md) |
| Calibration inputs and course/reference materials | Private course materials stay external. The calibration manifest records the external data revisions and file hashes. Full corrected Windows 11 notebook execution, Linux/GPU and independent official retraining remain outside the demonstrated verification level. [Sources and permissions](../EVIDENCE.md#sources-and-attribution) |

| Verified ZIP | SHA-256 |
|---|---|
| `football-evidence.zip` | `001fe10965eee58025686246abc22b6098663814104899952a9ac07691e570c5` |
| `m4-supplement.zip` | `e9596623964a332f65dfdfd167562f5314032cab08e4644db636f3dea2024bb0` |
| `m4-completion.zip` | `a89de94e9f026fcbfcffc4705b10ec20c5c7a929948c1ce86afade5667deb348` |
| `independent-ppo-diagnostics-18b8708.zip` | `b4159845116bf293f5de801296a717a96ca08bd95f4fc5c401cbeab357b8dd95` |

## Proposed owner-controlled edits

| Owner file | Proposed status text or action |
|---|---|
| `PROJECT_SCOPE.md` | Append a dated status note to v3.1. “M0–M4 are accepted at the frozen scientific checkpoint. Gate E closes the separately authorized extensions catalogued in docs/EVIDENCE.md. The original physics, reward, budgets and evaluation contract continue to govern the original experiments.” |
| `AGENTS.md` | Refresh “Current gate” to direct readers to the evidence index and owner’s master checklist. “For review, use saved-evidence verifiers. Use a detached checkout at the indexed commit for each extension. Training, collection, reserved evaluation and presentation require separate owner direction.” |
| `TODO.md` | Reconcile from the full master version at `a5e112a70bb341442afcb67667c76d63d247f090`. Record Gate E accepted, integration proposed, citations and archive checks delivered. After owner acceptance, record the merged SHA and PR #2 disposition. Retain the limitations, quarantined interval, future items and presentation hold. |

## Owner merge sequence

1. Review this draft against main and the integration-only diff above QA head `32caee2`. Confirm the audit, unchanged governance files, the preserved research refs and private artifact access.
2. If main advances, recheck the diff and evidence audit against the actual proposed merge tree. After approval, prefer a merge preserving ancestry so the QA commits remain explicitly reachable.
3. Leave [draft PR #2](https://github.com/assortedsphinx6/football-1v1-rl/pull/2) available during review. After the consolidated integration lands, verify main contains its head and then reconcile PR #2 as included if GitHub still lists it open. Keep the branches. Apply owner-governed documentation changes separately.

## Exact changed-file inventory

Relative to main `1c82861`. The original QA series accounts for 21 paths. Integration adds the evidence index, this handoff and the standalone audit, and revises the QA README. A means added and M means modified.

```text
A	.gitattributes
A	.github/workflows/qa-portability.yml
A	docs/EVIDENCE.md
A	docs/handoffs/final_integration.md
M	docs/handoffs/harley_presentation_handoff.md
M	docs/handoffs/konark_qa_handoff.md
M	docs/handoffs/m3_preflight.md
M	docs/handoffs/mohzak_calibration_handoff.md
A	docs/qa/konark_reproduction.md
A	docs/qa/portability.md
A	docs/qa/verify_evidence.py
M	notebooks/02_m2_readiness_archive.ipynb
M	notebooks/05_data_calibration.ipynb
M	README.md
M	results/m3_final/verify.py
M	results/m3_official/verify.py
M	results/m4_final/test_static.py
A	src/football_rl/qa/__init__.py
A	src/football_rl/qa/calibration.py
A	src/football_rl/qa/m3_tables.py
A	src/football_rl/qa/m4_inventory.py
A	src/football_rl/qa/m4.py
A	tests/fixtures/m4_prediction_witness.npz
A	tests/test_qa_portability.py
```
