# Reactive Feint v1 · Section 7 diagnostic readiness

**Decision requested.** Approve one serial Section 7 collection on the sealed commit on `research-mohzak-reactive-feint-v1` after reviewing the namespace check below. Coordinator 03 accepted the independent review of the [Section 6 implementation and receipt](https://github.com/assortedsphinx6/football-1v1-rl/commit/16e773ab01925eb00956286c7b6df9c40d170eb6). This delivery prepares the registered diagnostic. Empirical execution is pending the owner's release. [Section 7 source and schedule seal](section_7_seal.json)

## Registered run

| Item | Frozen setting |
| --- | --- |
| Assignment unit | 200 physical scenario IDs `[940000000, 940000200)`, ascending, then arm A0–A4, then keeper in the existing order. The matrix has 6,000 unique assigned encounters. |
| Attacker arms | A0 straight, A1 genuine continuation, A2 timed reversal, A3 unbaited reactive cut, A4 commitment-conditioned reversal. |
| Keeper comparators | Stationary, random, greedy, Rush, angle-aware and cautious pursuit. All original factories and the approved cautious wrapper are reused. |
| Pairing | Fixed direct and `bank=None`; paired scenario latent draws and seed-tagged bait sign by ID. Random keeper starts afresh with `random_keeper(3901, sid)` in each arm. Its common action prefix is verified at induction onset. |
| Ceilings | 6,000 attempted resets, 160 attempted transitions per reset, and 960,000 attempted transitions overall. One exclusive output at `artifacts/reactive-feint-v1/section-7-diagnostic-01`. |
| Primary estimand | A4 minus A2 attacker goal incidence against Rush across all 200 assigned starts. Positive percentage points favor A4. The 5 pp reference is descriptive. |
| Uncertainty | 10,000 PCG64 (`SeedSequence(0x52464253)`) bootstrap resamples of the ascending IDs, shared across cells. Report 2.5th and 97.5th percentiles, raw discordances, degenerate/sparse cases and truncation bounds. Analyses condition on the registered fixed keepers. |
| Integrity | Section 6 source/config, test and receipt remain byte-identical. Sealed snapshot includes the runner, inputs, trace codec, summary code and validation tests. Stage parser supports only Section 7. |

Ordered assignment SHA-256 `cd1bfd2b641bb1f9d028f3a1c1f906f2bcf1efaaed89dfe3e905452d6bd20422`. Source and registration seal SHA-256 `0e081a7e869769e1b5f29eca503efc3e46c9e932a9652875ae8f008311c0ea6c`. Section 6 receipt SHA-256 `32c6b207fa9910c896ebcbeccc46bfa36157509e336682d80f434a2bc4bfc927`. The Git commit binds this handoff and the seal snapshot in addition to the source and registration.

## Reservation check

At the December 5 check, integrated main was `1c82861d5062ea5e2f39d749b05f37de68e16413` and the central research branch was `800c005e84ece30b4b18367bfd996cddc8979a6b`. Compared the diagnostic range with the **16 other half-open intervals** in the latest C2 allocation update. There were zero intersections. This includes the four frozen M3 ranges, the other two Feint reservations, both ranges for C1/C2 and the D1/D2 evaluation and candidate training ranges. C1 v2 proposes the same 64 starts as the consumed original C1 diagnostic for a separately gated technical reproduction. [Central allocation update](https://github.com/assortedsphinx6/football-1v1-rl/blob/800c005e84ece30b4b18367bfd996cddc8979a6b/results/m3_failure_modes/gate_c2/allocation_update.json) · [Central preparation and C1 v2](https://github.com/assortedsphinx6/football-1v1-rl/blob/800c005e84ece30b4b18367bfd996cddc8979a6b/results/m3_failure_modes/SEQUENTIAL_HANDOFF.md)

Independently compared the target interval with the **20,366 unique M4 excluded IDs**, **120 frozen M4 starts** and **64 recorded C1 diagnostic starts**. Each comparison returned zero matches. These were reads of recorded identifiers and reservation metadata. The central register still records a separately reported Feint completion whose final experimental commit was awaiting authentication. The owner should confirm whether that work consumed any of these IDs before releasing collection. Coverage is limited to the published inventories and allocations. [M4 exclusion inventory](https://github.com/assortedsphinx6/football-1v1-rl/blob/1c82861d5062ea5e2f39d749b05f37de68e16413/results/m4_dataset/inventory.json) · [M4 partition](https://github.com/assortedsphinx6/football-1v1-rl/blob/1c82861d5062ea5e2f39d749b05f37de68e16413/results/m4_dataset/partition.json) · [C1 physical start ledger](https://github.com/assortedsphinx6/football-1v1-rl/blob/800c005e84ece30b4b18367bfd996cddc8979a6b/results/m3_failure_modes/gate_c1/diagnostic/physical_starts.csv) · [Central register](https://github.com/assortedsphinx6/football-1v1-rl/blob/800c005e84ece30b4b18367bfd996cddc8979a6b/docs/handoffs/m3_failure_mode_investigation.md#L363-L375)

## Reporting and interpretation

- Report all-assigned A4−A1, A4−A2, A4−A3 and A1−A0 goal incidence by keeper, plus the Rush-minus-cautious difference in A4−A2. Keep goals, saves, interceptions, misses, truncations, assigned counts, steps, prevention, conditional shot saves and release geometry visible. Keep missing assignments outside inference.
- At A1's pre-step `k_b+6`, compare realized signed keeper lateral velocity in A1 and A0. First verify the exact matched pre-bait state and keeper action prefix through the onset decision. Compute the signed A1–A0 velocity difference and the difference in change from their respective onset velocities. Preserve the two raw increments and early-release/terminal availability. The change in A1 alone can include motion already underway. A paired difference supports a bait-induced response at this landmark among encounters still in possession in both arms. It does not isolate a causal mechanism for goals or describe pairs lost to early events.
- For each switch, count time and movement along the opposite heading over realized possession segments only, including fractional contacts. Net signed movement starts at the switch and includes continued movement toward the bait while turning. Report zero opposite motion among interrupted switches, first opposite segment, full target attainment and interruption reasons. The raw ledger records lock, expiry, pass, contact and release events separately and counts A4 commitment and timing guard failures.
- Report the cautious comparator's radial cap and lateral cap separately, in their applied order. The denominator counts pre-shot observations submitted to the keeper, including the action on a release step. Show Rush-specific bait/reversal/opposite-motion counts and kept-versus-lost induction pairs alongside the primary result.
- Preserve all activation criteria from §5 of the design. Each of greedy, Rush and cautious needs at least 40 A4 baits. At least one needs 20 A4 switches. At least half of pooled A4 switches must realize opposite motion. Require one legal A1 release after bait against Rush, at least two observed switch ages, at least two distinct reversal counts and a complete valid population with zero unexplained misses or timeouts. An activation failure stays in the receipt at the registered budget.
- The hand-set Section 6 A2 and A4 fixtures both scored. That evidence verifies rule execution under a fixed keeper command. The Section 7 primary contrast compares complete rules, including possible differences in timing and release geometry. A favorable contrast alone cannot establish that deception or keeper momentum caused the effect. [Accepted mechanical receipt](mechanical_verification.json)

## Execution and readback

The runner checks exact assignment order, source and approval bindings, pinned inputs and a clean Git checkout before creating the exclusive output. It increments attempts before dispatch, verifies each transition with the shared actuator and event primitives, and writes an assignment journal and indexed 240-byte little-endian trace. Each trace row records the pre-step index, pre/post phase, pre/post mode, event, flags, physical states before and after motion, clock, realized elapsed time, headings and submitted keeper action. At the transition cap the packed file can reach 230.4 MB, plus JSON ledgers. Wall-clock throughput has yet to be measured on the real population.

After collection, offline verification checks exact assignment coverage, contiguous trace offsets, hashes, physical segments, release and outcome witnesses, cap counts and induction. It recomputes the summary from the recorded ledger. A first invariant or execution failure stops collection and retains the current attempted state, partial files and counters for review. The same output cannot be resumed or overwritten. A complete run with insufficient activation still retains its evidence. Any future result package should have the compact receipt and predeclared first-ID figures, with raw files ignored.

### Actual offline validation

Six tests passed using synthetic inputs and an inert interface that returns hand-authored frames. Coverage included registration and approval rejection, assignment/step caps, packed record roundtrip, collection and readback wiring, tamper/incomplete trace rejection, matched induction versus pre-existing momentum, contrasts and missing-assignment rejection. The pure summary implementation was also exercised on 6,000 manufactured ledger rows. The new physical auditor checked 315 previously recorded Section 6 transitions from direct, seeded A4 and hand-set A1/A2/A4 fixtures. The source journal hash matched the accepted receipt. This was readback of archived states. No `FootballEnv` construction, simulator reset or step, physical scenario draw or learned policy call occurred in Section 7 preparation. The accepted Section 6 suite was left intact. The real runtime remains to be verified under the separate release.

~~~sh
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  .venv/bin/python -m pytest -q -ra -p no:cacheprovider tests/test_reactive_feint_diagnostic.py
PYTHONPATH=src .venv/bin/python -B -m football_rl.reactive_feint_diagnostic plan --stage section-7
~~~

### Exact owner release requested

> Approve one Section 7 Reactive Feint v1 diagnostic on the reviewed commit and seal above, using only physical IDs `[940000000, 940000200)`. Run the fixed 6,000-assignment matrix once, with at most 160 transitions per reset and 960,000 total attempted transitions, in the registered exclusive output. Preserve all outcomes and stop on the first mechanical failure. Confirm the range remains unused by any separate Feint study. This approval covers Section 7 only.

After receiving and recording the owner's written decision, pass its local JSON transcription with `owner` set to `@assortedsphinx6`, `decision` to `approve`, `stage` to `section-7`, `commit` to the exact reviewed Git SHA, `seal_sha256` to the hash above, `output` to the registered relative path, and `authorization_reference` to the actual approval. The file binds the reported decision to the run. It does not independently authenticate the author of that decision.

~~~sh
PYTHONPATH=src .venv/bin/python -B -m football_rl.reactive_feint_diagnostic collect --stage section-7 \
  --approval artifacts/reactive-feint-v1/section-7-owner-approval.json \
  --output artifacts/reactive-feint-v1/section-7-diagnostic-01
PYTHONPATH=src .venv/bin/python -B -m football_rl.reactive_feint_diagnostic verify --stage section-7 \
  --output artifacts/reactive-feint-v1/section-7-diagnostic-01
~~~

**Proposed owner checklist update.** Record Coordinator 03 acceptance of Section 6 and the sealed Section 7 runner as ready for an execution decision. Leave the diagnostic result and Section 8 decision open.
