# Project TODO — The Art of the Finish

**Current coordination checkpoint: December 6, 2026 · D1/C3 closed negative; demonstration-initialized SAC passed the registered screen; shot accuracy v1 material strategic effect accepted; Konark independent Windows QA report reviewed, portability corrections pending.**

**Presentation: Monday, December 7, 2026, 3 PM Chicago time · 10 minutes + 5 minutes Q&A · all four teammates participate.**

## 1. Authority, status conventions and evidence

This is the maintained action list, not a new research specification. PROJECT_SCOPE.md and AGENTS.md remain binding. The [central H1–H15 / A01–A34 register](https://github.com/assortedsphinx6/football-1v1-rl/blob/df31ccc4d6bff0669652bf01dd9db9497edebdf6/docs/handoffs/m3_failure_mode_investigation.md) is authoritative for detailed historical scientific evidence. The [previous checklist](https://github.com/assortedsphinx6/football-1v1-rl/blob/5128ab1ad1e680526fd70987974c5e2a31708a16/TODO.md) remains immutable; the original December 4 TODO is also preserved verbatim in the historical section below. Current checkboxes supersede historical status, never evidence. P0 = presentation/validity or immediate blocker; P1 = high-value optional research; P2 = conditional research; P3 = deferred/non-core. A checked item means completion at its stated evidence level. All additional work is optional relative to the completed course scope. No empirical release, allocation of new scenario IDs, source/config change, team acceptance, merge or publication of private data is implied by this documentation commit.

| Evidence | Pinned source |
|---|---|
| Integrated main | [1c82861](https://github.com/assortedsphinx6/football-1v1-rl/commit/1c82861d5062ea5e2f39d749b05f37de68e16413) |
| Frozen M0–M4 | [2752761](https://github.com/assortedsphinx6/football-1v1-rl/commit/27527610ce9f31cf62d5ba95ccd2f526e74a1114), tree 3ec68f974665be768d20587c543038d6204f12b1 |
| Gate A / B1 / B2 | [Gate A](https://github.com/assortedsphinx6/football-1v1-rl/blob/b6fb0ab3cd763fdac49714888c4f4a35c50b6602/results/m3_failure_modes/HANDOFF.md), [B1](https://github.com/assortedsphinx6/football-1v1-rl/blob/b6fb0ab3cd763fdac49714888c4f4a35c50b6602/results/m3_failure_modes/gate_b1/INTERPRETATION.md), [B2](https://github.com/assortedsphinx6/football-1v1-rl/blob/b6fb0ab3cd763fdac49714888c4f4a35c50b6602/results/m3_failure_modes/gate_b2/INTERPRETATION.md) |
| C1 original stop / verifier repair | [Stopped diagnostic](https://github.com/assortedsphinx6/football-1v1-rl/blob/b6fb0ab3cd763fdac49714888c4f4a35c50b6602/results/m3_failure_modes/gate_c1/diagnostic/HANDOFF.md), [synthetic verifier](https://github.com/assortedsphinx6/football-1v1-rl/blob/b6fb0ab3cd763fdac49714888c4f4a35c50b6602/results/m3_failure_modes/gate_c1/verifier_revision/fixture_result/receipt.json) |
| C1 v2 / C2 / D1 preparation | [Sequential handoff](https://github.com/assortedsphinx6/football-1v1-rl/blob/b6fb0ab3cd763fdac49714888c4f4a35c50b6602/results/m3_failure_modes/SEQUENTIAL_HANDOFF.md), [decision packets](https://github.com/assortedsphinx6/football-1v1-rl/blob/b6fb0ab3cd763fdac49714888c4f4a35c50b6602/results/m3_failure_modes/DECISION_PACKETS.md) |
| D1 final primary | [2e3c5d0](https://github.com/assortedsphinx6/football-1v1-rl/blob/2e3c5d0349ab81906feaa1fda568a040ac6e428e/results/m3_failure_modes/d1_recovery_results/HANDOFF.md), [completion](https://github.com/assortedsphinx6/football-1v1-rl/blob/2e3c5d0349ab81906feaa1fda568a040ac6e428e/results/m3_failure_modes/d1_recovery_results/complete.json), [accounting](https://github.com/assortedsphinx6/football-1v1-rl/blob/2e3c5d0349ab81906feaa1fda568a040ac6e428e/results/m3_failure_modes/d1_recovery_results/accounting.json) |
| Demonstration-initialized SAC readiness | [3bbfe5b](https://github.com/assortedsphinx6/football-1v1-rl/blob/3bbfe5b607e5d70652565d91a4fd9a86f9e62777/results/m3_failure_modes/demo_init_sac/HANDOFF.md), [registration](https://github.com/assortedsphinx6/football-1v1-rl/blob/3bbfe5b607e5d70652565d91a4fd9a86f9e62777/results/m3_failure_modes/demo_init_sac/registration.json), [protocol](https://github.com/assortedsphinx6/football-1v1-rl/blob/3bbfe5b607e5d70652565d91a4fd9a86f9e62777/results/m3_failure_modes/demo_init_sac/PROTOCOL.md) |
| D1 fresh read-only closeout | [79579d9](https://github.com/assortedsphinx6/football-1v1-rl/blob/79579d961fcf46ce497413d5516a731c93d1b371/results/m3_failure_modes/d1_fresh_readback/HANDOFF.md), [results](https://github.com/assortedsphinx6/football-1v1-rl/blob/79579d961fcf46ce497413d5516a731c93d1b371/results/m3_failure_modes/d1_fresh_readback/results.json) |
| C3 scientific result | [ec688b5](https://github.com/assortedsphinx6/football-1v1-rl/blob/ec688b5ebbd12372eac84a74211d97c53e51c2f5/results/m3_failure_modes/c3_scientific/HANDOFF.md), [contrasts](https://github.com/assortedsphinx6/football-1v1-rl/blob/ec688b5ebbd12372eac84a74211d97c53e51c2f5/results/m3_failure_modes/c3_scientific/contrasts.csv), [readback](https://github.com/assortedsphinx6/football-1v1-rl/blob/ec688b5ebbd12372eac84a74211d97c53e51c2f5/results/m3_failure_modes/c3_scientific/readback.json) |
| C3 sealed | [4be3f9b](https://github.com/assortedsphinx6/football-1v1-rl/blob/4be3f9b1c38aa904a93074b6acfce9b53e9e7501/results/m3_failure_modes/gate_c3/HANDOFF.md), [protocol](https://github.com/assortedsphinx6/football-1v1-rl/blob/4be3f9b1c38aa904a93074b6acfce9b53e9e7501/results/m3_failure_modes/gate_c3/PROTOCOL.md) |
| D1 interrupted scientific run | [1179440](https://github.com/assortedsphinx6/football-1v1-rl/blob/117944037def58215fe229d0b724fb2c1f6037dc/results/m3_failure_modes/d1_scientific/HANDOFF.md), [interruption receipt](https://github.com/assortedsphinx6/football-1v1-rl/blob/117944037def58215fe229d0b724fb2c1f6037dc/results/m3_failure_modes/d1_scientific/interruption_receipt.json), [partial AUC](https://github.com/assortedsphinx6/football-1v1-rl/blob/117944037def58215fe229d0b724fb2c1f6037dc/results/m3_failure_modes/d1_scientific/partial_auc.csv), [actual replay exposure](https://github.com/assortedsphinx6/football-1v1-rl/blob/117944037def58215fe229d0b724fb2c1f6037dc/results/m3_failure_modes/d1_scientific/replay_exposure.csv) |
| Fresh batch | [4d836db](https://github.com/assortedsphinx6/football-1v1-rl/commit/4d836db143dc84a3138cc18092de832a9984b87e); four research-only commits after b6fb0ab, [C1 reconciliation](https://github.com/assortedsphinx6/football-1v1-rl/blob/4d836db143dc84a3138cc18092de832a9984b87e/results/m3_failure_modes/fresh_batch/gate_c1_v2/reconciliation.json), [C2 summary](https://github.com/assortedsphinx6/football-1v1-rl/blob/4d836db143dc84a3138cc18092de832a9984b87e/results/m3_failure_modes/fresh_batch/gate_c2/summary.json), [D1 smoke](https://github.com/assortedsphinx6/football-1v1-rl/blob/4d836db143dc84a3138cc18092de832a9984b87e/results/m3_failure_modes/fresh_batch/d1_smoke/RECOMMENDATION.md), [R1-A](https://github.com/assortedsphinx6/football-1v1-rl/blob/4d836db143dc84a3138cc18092de832a9984b87e/results/m3_failure_modes/fresh_batch/r1a/HANDOFF.md) |
| Earlier central batch | [b6fb0ab](https://github.com/assortedsphinx6/football-1v1-rl/blob/b6fb0ab3cd763fdac49714888c4f4a35c50b6602/results/m3_failure_modes/controlled_batch/HANDOFF.md); five commits, 28 changed files relative to 800c005, research/docs only |
| Mohzak | [Section 6 mechanics](https://github.com/assortedsphinx6/football-1v1-rl/blob/08e4280a5cf782e66bd45d0d0e6045d63b7922d4/results/reactive_feint_v1/mechanical_verification.json), [Section 7 readiness](https://github.com/assortedsphinx6/football-1v1-rl/blob/08e4280a5cf782e66bd45d0d0e6045d63b7922d4/results/reactive_feint_v1/SECTION_7_READINESS.md) at 08e4280 |
| Presentation | [Meeting brief](https://github.com/assortedsphinx6/football-1v1-rl/blob/6da76d2a7ba45b3c435f86f75a1c213cdd62e3c1/docs/handoffs/FINM33165_Final_Project_Meeting_Brief.md), [current evidence index](https://github.com/assortedsphinx6/football-1v1-rl/blob/b6fb0ab3cd763fdac49714888c4f4a35c50b6602/results/m3_failure_modes/PRESENTATION_EVIDENCE.md) |
| Independent design reports (proposals, not experiments) | [Exploration and critical reassessment](https://chatgpt.com/share/6b14bc8a-c85c-83ea-a8b6-2f48c045b61b), [Reachability](https://chatgpt.com/share/6b14bcea-d7cc-83ea-9cd9-1d37807b75a5), [Shot accuracy](https://chatgpt.com/share/6b14bce4-7444-83ea-b785-81b5fca95bad) |

**Current reality:** original M0–M4 complete. Gate A, B1/B2 accepted. C1 v2 technical reproduction and fresh assessment, C2 diagnostic and fresh assessment, D1 synthetic and live mechanical smoke all have passing published receipts. R1-A has delivered a read-only reachability census and candidate R1-B allocation. D1 original invocation interrupted; separate seed 103 recovery passed, all six training cells and all 3,000 diagnostics completed, early rescue criterion failed (+2.50 pp); five fresh ledgers authenticated and analyzed read-only, sixth unresolved. C3 completed its full registered census, proximity and wall safeguards failed, zero interceptions, E1 held. R1-B remains unexecuted/unreleased. Shot accuracy v1 isolated pilot completed; primary −12.50 pp adaptive Rush-minus-Angle interaction. Demo-initialized SAC completed at 98ef930, registered fresh screen passed (+9.33 pp interception, +9.67 pp prevention); early loss of imitation behavior and partial recovery. Shot accuracy linked into central research register as separate strategic extension, no baseline change. Konark QA report at fc0a7a1 reviewed; 144 tests passed after Windows workarounds, fixes not implemented. Original C1 v1 stays stopped. Mohzak Section 6 accepted mechanically; Section 7 sealed with offline tests, no pilot yet. Konark's published QA report is authenticated at document level; local logs and independent Windows rerun not verified, portability fixes pending. Original scientific baseline and main unchanged at observed heads. No final integrated deck or rehearsal confirmed. Coordinator checked remote inventory, compact receipts, summary and C2 encounter CSV; independently recomputed grouped medians/outcome counts and inspected D1 smoke source. No independent local checkpoint/ledger execution, full manifest rehash, bootstrap rerun or teammate-machine reproduction. Treat local raw-ledger byte equality and detailed test results as published execution evidence. Recheck heads, seals, imports, private reservations and consumed budgets at each release.

### 1.1 Next-action dispatch (do not wait for optional experiments to prepare slides)

| Order | Owner/workstream (proposed unless already assigned) | Concrete next deliverable | Gate |
|---|---|---|---|
| 0, parallel | All four / Utsav coordinates | Finalize slides, evidence freeze, script and rehearsal | Mandatory; Sunday Dec 6 cutoff for new research |
| Closed | Central 02 Codex | D1 primary negative and five-ledger fresh read-only closeout complete | No new D1 interaction or retry; seed102 low missing, full contrast only partially identified |
| 1, parallel | Coordinator 03 / central or delegated read-only Codex | Review R1-A certificates and decide whether R1-B matched Rush comparison is necessary | R1-A published; no new rollouts without separate approval; no tuning on revealed assessments |
| 1, parallel | Mohzak, existing Feint workstream | Review sealed Section 7 and confirm no prior private allocation; request pilot release | 6,000 encounters only if approved |
| 1 | Konark / dedicated QA Codex | Fix high-priority portability defects D1–D4 on a separate branch; assess D5–D8 and M4 archive issue without weakening provenance | Owner release of code fixes, no scientific reruns or merge; QA report accepted within stated scope |
| Closed | Central 02 Codex | Demonstration-initialized SAC complete and accepted; registered terminal screen passed | 614,400 online steps, 6,000 supervised updates, 4,200 eval encounters; no repeat/extension |
| Closed | Existing Central 02 Codex, C3 isolated worktree | C3 complete; negative screen | 1,056 encounters consumed; no repeat or rho tuning on revealed bank |
| 1, parallel | Existing Central 02 Codex | Proposed bridge: frozen six-policy hybrid SAC robustness under 0°/4° shot noise, using separate worktree and new paired starts | Design/mechanical preparation only; no training, original banks or checkpoint selection; owner review before empirical release |
| 1, parallel | Existing Shot Accuracy v1 Codex | Proposed Reactive Release v1: fixed vs pressure-triggered release crossed with 0°/4° execution uncertainty | Separate branch, exact fixed-timing parity, synthetic validation only; owner review before pilot |
| 3 | Team, conditional | Matched multi-device SAC exploration training; reactive timing/accuracy experiments | Only after mechanism evidence; outside mandatory presentation |
| 4 | Conditional backlog | PPO conditional likelihood, retention, richer features, offline robustness and combined strategy | See sections 3–8; no automatic expansion |

At every handoff: deliver exact commit, actual counters, compact numerical evidence, raw trace hashes, negative/null outcomes, blockers and remaining choices. Stop dependent work on failure, preserve consumed budgets and do not retry automatically. Avoid redundant preparation loops. The owner should explicitly choose or defer each new empirical allocation. Sunday evening is the planned hard cutoff for new pre-presentation experiments; use accepted frozen evidence if optional tasks remain incomplete. Exam preparation remains protected.

## 2. Completed scientific work (accepted)

- [x] M0: audited original IITK reference and independently reproduced mathematical reset, streak/acceleration and terminal fixtures (save step 88; unopposed goal step 90); executed notebook 00; distinguish original versus enhanced task. Historical original SAC/PPO curves not reproduced.
- [x] M1: shared stylized 2D 1v1 ground-shot simulator; seeded randomized starts; bounded keeper speed/acceleration; independent ball flight; swept collision, strict posts/event ordering, terminal/truncation contract; observation/action and reward interfaces; physics tests and Gymnasium/SB3 checks; initial heuristics, replay visualization, PPO smoke/reload; notebook 01.
- [x] M2: direct, seeded sinusoidal dribbling and held-out adaptive aim; stationary, random, greedy, rush and angle-aware heuristics; independent banks; PPO/SAC infrastructure and timed pilots; extended sparse seeds 17/23; historical reward and action sandboxes A/B; capacity/symmetry and frozen GAE diagnostics. B3 selected by development criteria; sparse SAC, gamma .99, unchanged pitch and GAE .95 approved. Potential shaping tested but not adopted; adapted IITK terminal-distance reward rejected; higher-lambda training not executed.
- [x] Calibration: StatsBomb and Metrica extraction, 05 notebook, depth/angle/endpoints/keeper movement and planar ball-flight proxies, reach/dt sensitivity (2,600 historical encounters), four limitations follow-up, 137 source-file same-author cold rerun and acceptance of unchanged physical defaults. Do not rerun these solely for presentation. Independent reproduction and attribution remain below.
- [x] M3 preflight: official config m3-official-v1 frozen, exact six-run allocation, test/reload receipts, separate one-time final access. All six runs (PPO/SAC seeds 0/1/2, 204,800 interactions each; 1,228,800 total), 6,600 development encounters; fixed endpoints, 16,500 final encounters / 691,717 steps, 44 outcome summaries and 132 paired intervals. Official learning/evaluation notebooks 02 and 03 accepted, figures and results integrated. No official reruns authorized.
- [x] M4 feasibility decision and preflight (e679ec1); mixed-quality 300 demonstration episodes on 120 starts; episode-based 240/60 split, 9,245/2,188 rows, 11,433 total; dataset, partition, submitted action contract, exclusions and provenance frozen (5d0e5f7).
- [x] M4 BC and IQL implementations and six fits (16b66bc); 5,000 updates each, 3.84m training row uses, 60,000 Adam steps, zero simulator calls during fitting and correct terminal-vs-timeout treatment. Original M4 C1/C2 names are dataset/fitting milestones, not the new Gate C1/C2 experiments.
- [x] M4 final evaluation (e5032a1), 9,000 encounters / 368,861 transitions, paired BC/IQL and historical heuristic/online comparators; 04 notebook and figures executed/accepted (2752761); final integration. 25,500 official final encounters across M3/M4. All six official notebooks complete.
- [x] A01–A04: preserved original online/offline checkpoints, data, configs, manifests, ledgers and restore receipts. Original scientific result/configuration freeze accepted; historical documentation checkboxes for M4 authorization/generation/fit/final/notebook are superseded.
- [x] A05/A34: central Gate A source/evidence/literature audit, complete action/hypothesis disposition; recovered original independent PPO diagnostic ZIP (30,639,778 bytes, 37 hashed payloads plus inventory); all six official online ZIPs include endpoint optimizer evidence. Intermediate official checkpoints/replay arrays not found in inspected locations. Do not invent or repeat absent historical evidence.
- [x] A06–A11 partial/completed diagnostic work: recovered first-trough SAC last-minibatch entropy and temperature arithmetic; historical PPO first-passage/retention evidence; replay terminal prevalence, reward pathologies, reference/actuator/observation audit. Historical causal mechanisms remain open.
- [x] A07/A29–A30: B1 evaluated six offline endpoints on 9,245 training rows; IQL gradient rotations 34.2/76.5/42.5 degrees despite ESS/N near 99%; 274/275 minimum target-Q bound violations in flight; all 720 terminal targets equal reward. Endpoint findings accepted, no historical causal conclusion.
- [x] A06–A10: B2 evaluated six online endpoints, same 7,990 pre-release rows; SAC 1 commanded +3.559 m/s toward ball vs −3.549/−1.291 peers; projection, reflection, entropy and value/critic diagnostics accepted. These are desired commands, not realized trajectory persistence.
- [x] A20–A22 preparation: original C1 protocol/runner/reservation seal verified; C2/D1/D2 decision packets and presentation evidence index published; subsequent results and outstanding releases are recorded below.
- [x] A15: Mohzak's Gate A theory/design delivery authenticated; later mechanical evidence accepted at the stated level below.
- [x] A27 partial: meeting brief and evidence index published. Official result figures/notebooks available; editable deck and final figure selection still pending.

## 3. Immediate active checklist — central research and new mechanism work

### P1 C1 v2 — complete-rule aim comparison (A12/A20; H7/H10)

- [x] Original C1 diagnostic stopped after 1,024 encounters, 42,495 transitions, 49.059695875 s; original live digest failure and evidence retained, never retroactively passed.
- [x] Synthetic verifier correction: all six conditions passed, independent source reconstruction/hash review completed; separately sealed v2 registration with strict receipt/version/counter checks.
- [x] Technical reproduction on original 64 IDs [950000000,950000064): 1,024 encounters, 42,495 transitions, 19.402222042 s. All 512 paired rows byte-identical to v1 per reconciliation; all eight contrasts and sixteen outcome decompositions agree; six initial/final live digest pairs identical. [Receipt](https://github.com/assortedsphinx6/football-1v1-rl/blob/b6fb0ab3cd763fdac49714888c4f4a35c50b6602/results/m3_failure_modes/controlled_batch/gate_c1_v2/checks.json) · [Reconciliation](https://github.com/assortedsphinx6/football-1v1-rl/blob/b6fb0ab3cd763fdac49714888c4f4a35c50b6602/results/m3_failure_modes/controlled_batch/gate_c1_v2/reconciliation.json). Ledger SHA-256 85af5a4b02d31f9794352be5e8d5ab29fd5bdcb44014718d59f6db8636b1ec83. Incoming release observation hash is stored, not a separate complete release-state hash; internal equality checked by runner. Technical reproduction is accepted at published-receipt level, not independent fresh inference.
- [x] Diagnostic outcome: Rush 23 common interceptions, 41 common releases, 33 direct vs 10 adaptive saves, 87.5% vs 51.5625% prevention, −35.9375 pp (paired diagnostic interval −48.4375 to −25); conditional save −56.0976 pp. Zero gains, 23 losses. Original v1 stopped status unchanged. Cumulative consumed 2,048 encounters, 84,990 transitions, 68.461917917 s; amended lifetime ceilings 4,096 encounters, 534,015 transitions and 1,800 s. No reallocation of unused diagnostic caps.
- [x] Fresh C1 assessment completed: [950001000,950001128), 1,024 pairs/2,048 encounters, 84,358 transitions, 21.305404208 s; 105 inputs rehashed, six matching live digests and all decompositions/bootstrap reconciled per published receipt. [Receipt](https://github.com/assortedsphinx6/football-1v1-rl/blob/4d836db143dc84a3138cc18092de832a9984b87e/results/m3_failure_modes/fresh_batch/gate_c1_v2/checks.json) · [Contrasts](https://github.com/assortedsphinx6/football-1v1-rl/blob/4d836db143dc84a3138cc18092de832a9984b87e/results/m3_failure_modes/fresh_batch/gate_c1_v2/contrasts.csv). Lifetime 4,096 encounters, 169,348 transitions, 89.767322125 s; full encounter allocation consumed. No additional C1 run authorized.
- [x] Fresh C1 outcome: Rush 28 common interceptions and 100 common releases, 77 direct vs 30 adaptive saves, 82.03125% vs 45.3125% prevention, −36.71875 pp (published paired interval −45.3125 to −28.125); zero gains/47 losses. SAC1 −46.09375 pp; all eight complete-rule contrasts negative, zero gains across all eight; PPO and SAC0 adaptive prevention zero. No pooling with diagnostic. This is continuous direct versus five-target adaptive, not isolated adaptivity; matched-support comparison remains separate candidate. Compact outcomes checked, local raw trace and bootstrap not independently rerun.

### P1 C2 — fixed-policy native stochastic deployment (A08/A20; H2/H13)

- [x] Shared verifier accepted; exact registered native action/RNG, physical persistence, fractional terminal and paired bootstrap synthetic tests passed.
- [x] Diagnostic [950010000,950010064): 768 encounters, 35,162 transitions, 16.610888666 s; six matching initial/final digests; independently regrouped published encounter CSV (768 rows, 64 per endpoint/mode). [Result](https://github.com/assortedsphinx6/football-1v1-rl/blob/b6fb0ab3cd763fdac49714888c4f4a35c50b6602/results/m3_failure_modes/controlled_batch/gate_c2/RESULT.md) · [Receipt](https://github.com/assortedsphinx6/football-1v1-rl/blob/b6fb0ab3cd763fdac49714888c4f4a35c50b6602/results/m3_failure_modes/controlled_batch/gate_c2/checks.json).
- [x] PPO median longest realized pre-release approach ≥1 m/s, deterministic → stochastic: seed0 1.05→0.45 s, seed1 .55→.25 s, seed2 .825→.20 s. Equal-seed change −.508333 s, published conditional stratified bootstrap 95% interval −.6417 to −.4083 s. No PPO interceptions in either mode, pre-release minimum separation increased for all PPO seeds, possession median unchanged 1.775 s. Mean within-encounter command variance rose .014–.017 to .681–.688 (sum of component variances, visitation-dependent). SAC1 1.65 s and 8 interceptions both modes; SAC0 zero both, SAC2 4→3 interceptions. This is evidence against the simple claim that native independent stochastic deployment improves useful pursuit of these endpoints. It does not identify historical training causation or a correlated-noise effect. Some outgoing terminal ball coordinates absent, so recorded interval minima cannot all be independently reconstructed.
- [x] Fresh C2 assessment completed: [950011000,950011064), 768 encounters, 33,135 steps, 30.926623375 s, all six digest pairs matched. [Receipt](https://github.com/assortedsphinx6/football-1v1-rl/blob/4d836db143dc84a3138cc18092de832a9984b87e/results/m3_failure_modes/fresh_batch/gate_c2/checks.json) · [Summary](https://github.com/assortedsphinx6/football-1v1-rl/blob/4d836db143dc84a3138cc18092de832a9984b87e/results/m3_failure_modes/fresh_batch/gate_c2/summary.json). Combined 1,536 encounters, 68,297 steps, 47.537512041 s; encounter allocation consumed. No rerun.
- [x] Fresh C2 independently regrouped all 768 published encounter rows: PPO median pursuit 1.05→.40, .70→.275, .80→.30 s; equal-seed difference −.525 s (published stratified 95% CI −.667 to −.400), zero PPO interceptions in both modes. SAC1 10→7 interceptions; SAC0/2 zero. Diagnostic reduction −.5083 s replicates. Conditional fixed endpoints and one noise path per ID, not historical training causation. Local raw ledger/bootstrap not independently rerun; incomplete outgoing terminal coordinates remain. Do not use revealed fresh bank to tune C3.

### P1 D1 — temperature and termination-incentive investigation (A06/A09/A21; H1/H4/H6)

- [x] Isolated research harness implemented with native SAC observation, actual replay slots, optimizer counters, immutable snapshots and paired warm-up. Original missing-registration snapshot test failure preserved. Mock replay/AUC tests passed.
- [x] Single missing snapshot witness passed on published manifest in 3.4355 s, no environment calls or optimizer steps; detects replay/stream drift, stable digest, no temperature grad, exclusive output. [Receipt](https://github.com/assortedsphinx6/football-1v1-rl/blob/b6fb0ab3cd763fdac49714888c4f4a35c50b6602/results/m3_failure_modes/controlled_batch/d1_snapshot/receipt.json). Synthetic isolation is not yet live native-update validation.
- [x] Mechanical-only driver and seal prepared, source reviewed at a static level, not executed. [Protocol](https://github.com/assortedsphinx6/football-1v1-rl/blob/b6fb0ab3cd763fdac49714888c4f4a35c50b6602/results/m3_failure_modes/controlled_batch/d1_smoke/PROTOCOL.md) · [Seal](https://github.com/assortedsphinx6/football-1v1-rl/blob/b6fb0ab3cd763fdac49714888c4f4a35c50b6602/results/m3_failure_modes/controlled_batch/d1_smoke/registration.json). Seed 141 / stream 39441; train [950040000,950041024), eval 950041024; two arms auto/auto_0.01, 512 identical ordered warm-up rows per arm then one actual native transition/update each, 1,026 train transitions, two eval encounters ≤320 eval steps, 300 s, 64 MiB total / 2 MiB per file, one active CPU/thread. Distinct mechanical-only output; no scientific population consumed.
- [x] D1 single mechanical pair passed: 1,026 train transitions, 2 eval encounters/138 steps, 19.409675458 s (19.550 s invocation), 400,412 payload bytes. Both 512-row warm-up hashes, 64 replay indices and all Adam step counters matched; native entropy/soft target/loss readback and snapshot reload/isolation passed per published receipt. Both conceded at step 69. [Receipt](https://github.com/assortedsphinx6/football-1v1-rl/blob/4d836db143dc84a3138cc18092de832a9984b87e/results/m3_failure_modes/fresh_batch/d1_smoke/checks.json) · [Readback](https://github.com/assortedsphinx6/football-1v1-rl/blob/4d836db143dc84a3138cc18092de832a9984b87e/results/m3_failure_modes/fresh_batch/d1_smoke/readback.json). Mechanics only, no treatment-performance estimate; allocation consumed. Do not rerun.
- [x] Original full D1 owner release and single invocation executed; [closeout authorization](https://github.com/assortedsphinx6/football-1v1-rl/blob/ea9313fe829ff8072929d6ed91bd032354653ea1/results/m3_failure_modes/fresh_batch/HANDOFF.md) included automatic terminal fresh evaluation, sealed against interim choices. Original 3 pairs seeds 101–103 / streams 39101–39103, auto versus auto_0.01, target −2, 245,760 transitions, 3,000 diagnostic and 600 fresh encounters, 5,400 s cap; fixed primary rule unchanged. Invocation interrupted externally before seed 103 began; no native exit/stop receipt. Do not treat as completed or failed scientific hypothesis.
- [x] D1 partial evidence: four 40,960-step cells, 163,840 training transitions, 2,048 warm-up and 161,792 updates per optimizer, 10,354,688 sample-row uses; 20 snapshots reconciled, 83 raw files preserved (1,049,641,795 bytes), manifest SHA f9617ea606d61f1838de3157aa629b0c4586162b969cb9b3953b4becb5bb27c6. 2,000 diagnostic encounters/89,109 steps and 300 recorded fresh/12,485 steps. Fourth 102 low-temperature terminal fresh ledger and final live isolation barrier absent: debit conservatively up to 100 additional encounters/16,000 steps, no retroactive completion. Last monitor 2,104.341 s lower bound only; exact end time/signal unknown. Measured elapsed already 3.50x historical reference, not isolated profiler cost. [Receipt](https://github.com/assortedsphinx6/football-1v1-rl/blob/117944037def58215fe229d0b724fb2c1f6037dc/results/m3_failure_modes/d1_scientific/interruption_receipt.json) · [resources](https://github.com/assortedsphinx6/football-1v1-rl/blob/117944037def58215fe229d0b724fb2c1f6037dc/results/m3_failure_modes/d1_scientific/resources.json).
- [x] Early diagnostic AUC independently computed from published curves: 101 16.25→25.00 (+8.75 pp), 102 19.25→22.00 (+2.75 pp), observed-pair mean +5.75 pp; both arms tied at 40% and 41% endpoint diagnostic prevention, respectively. All three required for rescue: seed 103 gain ≥3.5 pp is necessary/sufficient given the observed two and fixed criterion. Not a claim of rescue, not improved endpoint performance. Fresh outcome labels remain sealed. [Curves](https://github.com/assortedsphinx6/football-1v1-rl/blob/117944037def58215fe229d0b724fb2c1f6037dc/results/m3_failure_modes/d1_scientific/diagnostic_trajectories.csv).
- [x] Seed-103-only recovery prepared and sealed at [14e27e7](https://github.com/assortedsphinx6/football-1v1-rl/blob/14e27e781a409919ddeffad32434b2fb7802fbe8/results/m3_failure_modes/d1_recovery/HANDOFF.md), registration SHA-256 dd7ea422ab2f40080fb938a66e26c64db172a6fbb3d16ed5ef7d6c61993c64bf. All 83 original raw /29 published D1 files matched per custody receipt. Reported host shutdown and next boot bound original elapsed to 2,144.394 s (last monotonic sample 2,104.341 s); conservative charge 2,160 s leaves 3,240 s within original 5,400 s. Exact exit signal and shutdown initiator unknown. Actual-worktree synthetic LaunchAgent success after submitter exited, warm-up mismatch, timeout descendant cleanup, supervisor-loss postmortem and pinned verify-only passed, zero scientific interactions/updates. Coordinator reviewed published worker, supervisor, evidence, protocol and receipt; not local tests or host logs independently rerun. [Validation](https://github.com/assortedsphinx6/football-1v1-rl/blob/14e27e781a409919ddeffad32434b2fb7802fbe8/results/m3_failure_modes/d1_recovery/validation.json) · [Protocol](https://github.com/assortedsphinx6/football-1v1-rl/blob/14e27e781a409919ddeffad32434b2fb7802fbe8/results/m3_failure_modes/d1_recovery/PROTOCOL.md).
- [x] Owner released one registered seed-103 recovery; one LaunchAgent run, exit 0, no retries, 81,920 training transitions /80,896 native updates per optimizer, 1,000 diagnostic encounters/44,886 steps and 200 fresh/8,483 steps, both initial and warm-up hashes matched, ten snapshots and both terminal isolation checks passed per receipts. Recovery 1,271.344 s; cumulative charged 3,431.344/5,400 s. Original 83 files and 29 published files preserved, 72 recovery raw files 525,648,966 bytes. Lifetime six trained cells 245,760 transitions, 242,688 updates per optimizer; 3,000 diagnostic encounters/133,995 steps; 500 documented fresh/20,968 steps plus uncertain 100/16,000 charged; combined documented 154,963 steps/debited 170,963. Full encounter allocation charged. Original invocation interrupted; seed102 low fresh ledger/final isolation unresolved. [Receipt](https://github.com/assortedsphinx6/football-1v1-rl/blob/2e3c5d0349ab81906feaa1fda568a040ac6e428e/results/m3_failure_modes/d1_recovery_results/complete.json) · [OS exit](https://github.com/assortedsphinx6/football-1v1-rl/blob/2e3c5d0349ab81906feaa1fda568a040ac6e428e/results/m3_failure_modes/d1_recovery_results/exit_readback.json) · [Accounting](https://github.com/assortedsphinx6/football-1v1-rl/blob/2e3c5d0349ab81906feaa1fda568a040ac6e428e/results/m3_failure_modes/d1_recovery_results/accounting.json).
- [x] Partial entropy/retention analysis: in both control early windows (513–10,240) all 9,728 batch alpha*h products exceeded illustrative .0101 threshold, low-temp 262/550; controls possession mean critic targets ~7.43/7.59 versus −.186/−.174. This is soft value, not external return; varying entropy/phase/visitation and outcome-conditioned durations prevent causal mediation claims. Lower temp improved early AUC but pursuit did not increase consistently (101 −.22→+.41 m/s; 102 −.22→−.33 m/s). One training interception, 101 low-temp at 8,664; 48 resident slots, 96 terminal +4,636 earlier-row sample uses after completion, diagnostic interception at 10,240 lost at three later checkpoints, other three cells no discoveries. Retention/optimization alternative strengthened; no proof experience alone sufficient or exposure causal. [Handoff](https://github.com/assortedsphinx6/football-1v1-rl/blob/117944037def58215fe229d0b724fb2c1f6037dc/results/m3_failure_modes/d1_scientific/HANDOFF.md) · [Exposure](https://github.com/assortedsphinx6/football-1v1-rl/blob/117944037def58215fe229d0b724fb2c1f6037dc/results/m3_failure_modes/d1_scientific/replay_exposure.csv).
- [x] D1 registered diagnostic primary complete and negative: seed 101 +8.75, 102 +2.75, 103 −4.00 pp, mean +2.50 pp; both requirements fail (not all positive; mean <5). Independently recompute early AUC from 30 published curve rows. Terminal diagnostic control/low 40/40,41/41,23/36%; secondary mean endpoint gain +4.33 pp, not primary or fresh. Early entropy pressure reduced in all pairs (controls all 9,728 updates above illustrative .0101 reference, low 262/550/378); pursuit effects heterogeneous, 101 −.222→+.413, 102 −.217→−.328, 103 −.276→−.267 m/s. Two single training discoveries: 101 low at 8,664, 96 terminal/4,636 prior-row uses and diagnostic loss; 103 control at 39,085, 2 terminal/153 prior-row uses and final diagnostic interception with retention unmeasured. No causal mediation, no universal improvement, no evidence low alpha reliably resolves pursuit. [Final handoff](https://github.com/assortedsphinx6/football-1v1-rl/blob/2e3c5d0349ab81906feaa1fda568a040ac6e428e/results/m3_failure_modes/d1_recovery_results/HANDOFF.md) · [Mechanisms](https://github.com/assortedsphinx6/football-1v1-rl/blob/2e3c5d0349ab81906feaa1fda568a040ac6e428e/results/m3_failure_modes/d1_recovery_results/mechanism_summary.csv). Keep original fixed alpha recipe for initial E1 unless separate factorial design approved.
- [x] D1 fresh read-only closeout [79579d9](https://github.com/assortedsphinx6/football-1v1-rl/blob/79579d961fcf46ce497413d5516a731c93d1b371/results/m3_failure_modes/d1_fresh_readback/HANDOFF.md): all five available ledgers and terminal snapshots matched per custody readback. Seed101 control/low 43/45% (+2 pp, CI −12,+16), seed103 30/34% (+4 pp, CI −11,+18); complete-pair mean +3 pp conditional paired CI [−7,+13]. Seed102 control 41%, missing low ledger and isolation unresolved; identification bounds (6−41)/3 to (6+100−41)/3 = [−11.67,+21.67] pp, not confidence interval. 101 low one fresh interception, other four zero. Zero new interactions. Registered early criterion still negative; C3 and D1 integrated into central register/presentation index. [Results](https://github.com/assortedsphinx6/football-1v1-rl/blob/79579d961fcf46ce497413d5516a731c93d1b371/results/m3_failure_modes/d1_fresh_readback/results.json)

### P1 R1 — physical reachability and residual control opportunity (new subactions of A10/A12/A20/A31; H2/H5/H7/H10/H13)

- [x] Independent analytical research delivered: exact free-space reset displacement S_h(Nh)=h sum_{j=1}^N min(jAh,V), h=.05, A=8, V=4.5; at grid times t≥.55, S_h=4.5t−1.155. From rest at grid times, disc intersect legal keeper rectangle is attainable by scaled straight-line motion in counterfactual no-contact dynamics. Earliest swept contact, release step and goal-first tie still matter. At nonzero velocity use momentum-aware reachable bounds; wall velocity resets invalidate a naive global acceleration bound. One 50 ms release step uses action selected before shot velocity is observed. Static shot clearance is not dynamic saveability. Rush vs Greedy adaptive 134 vs 133 I and 76 vs 38 S; Rush/Angle share flight controller but differ in release-state preparation. No population-level oracle result yet.
- [x] R1-A read-only inventory delivered; C2 diagnostic/fresh complete peer possession prefixes for 128 IDs; 1,536 encounters, 68,297 intervals, terminal outgoing ball coordinate missing. M4 training-only 9,245 rows, 240 encounters, 96 IDs; 60 archived M2 traces over two development IDs; no additional scenarios/inference/training. [Inventory](https://github.com/assortedsphinx6/football-1v1-rl/blob/4d836db143dc84a3138cc18092de832a9984b87e/results/m3_failure_modes/fresh_batch/r1a/inventory.json) · [Handoff](https://github.com/assortedsphinx6/football-1v1-rl/blob/4d836db143dc84a3138cc18092de832a9984b87e/results/m3_failure_modes/fresh_batch/r1a/HANDOFF.md).
- [x] R1-A analytic bounds and five hand-authored tests published; inspected bounds.py/analyze.py for grid/fractional displacement, swept distance, wall-aware component envelopes, strict goal-tie and verified constructive constant-command witnesses. [Bounds](https://github.com/assortedsphinx6/football-1v1-rl/blob/4d836db143dc84a3138cc18092de832a9984b87e/results/m3_failure_modes/fresh_batch/r1a/bounds.py) · [Tests](https://github.com/assortedsphinx6/football-1v1-rl/blob/4d836db143dc84a3138cc18092de832a9984b87e/results/m3_failure_modes/fresh_batch/r1a/test_output.txt). Independent review of compact outputs/source, not raw ledger reconstruction or test rerun. Privileged feasibility not achievable observation-only guarantee; local post-release and pre-release optima not additive. Adaptive/feint counterfactuals require endogenous opponent dynamics.
- [x] R1-A result: fresh C2 19/64 feasible pre-release (4/32 direct, 15/32 dribbling), 45/64 impossible, zero unresolved. PPO 0/19 in all modes; SAC1 deterministic 10/19 (52.6%), stochastic 7/19 (36.8%), −15.8 pp exploratory paired CI −33.3 to 0; diagnostic separately 20/64 feasible. Among 461 fresh conceded policy-encounters, 295 (64.0%) locally impossible from first observed flight, 92 (20.0%) constructive feasible alternative, 74 (16.1%) unresolved. 80/92 feasible cases static clearance >.7m. Independently counted published opportunities/landmarks CSV; not impossibility from reset, not causal allocation across independent episodes, not proof of full-game optimum. [Opportunity certificates](https://github.com/assortedsphinx6/football-1v1-rl/blob/4d836db143dc84a3138cc18092de832a9984b87e/results/m3_failure_modes/fresh_batch/r1a/opportunities.csv) · [Landmarks](https://github.com/assortedsphinx6/football-1v1-rl/blob/4d836db143dc84a3138cc18092de832a9984b87e/results/m3_failure_modes/fresh_batch/r1a/landmarks.csv).
- [ ] R1-B optional: existing evidence answers basic C2 opportunity census but lacks matched Rush and full outgoing terminal audit. Candidate [950042000,950042064), 64 balanced direct/dribbling starts × Rush and six deterministic online endpoints =448 encounters ≤71,680 steps, one thread, no learning. [Namespace](https://github.com/assortedsphinx6/football-1v1-rl/blob/4d836db143dc84a3138cc18092de832a9984b87e/results/m3_failure_modes/fresh_batch/r1a/r1b_namespace.json). Recheck all current reservations/private runs, exact trace contract and owner authorization; only if comparative question merits allocation. Capture full latents, positions/velocities, planned/realized endpoints, event fractions, wall reactions and first flight states; leave unresolved bounds unknown. Do not reopen C2 banks.

### P1 C3 — correlation-matched physical exploration (A08/A22/A23/A24; H2/H3/H4/H5/H8)

- [x] Independent exploration design and critical reassessment: white versus stationary AR(1) epsilon_t=rho*epsilon_(t−1)+sqrt(1−rho²)*eta_t, rho=.90 (~.475 s correlation time near .5625 s acceleration time), equal fixed-time innovation marginal variance; closed-loop conditional action distribution need not match. B2 retreating SAC means and similar dispersion, historical PPO B2/B3 multiple changed optimizer parameters, native gSDE collector resets with train_freq=1, transformed PPO explicitly rejects use_sde. Negative C2 result supports testing temporal structure, not raising independent noise. Correlation can reinforce retreat/wall occupancy; discovery, optimization and retention compete as explanations.
- [x] C3 isolated [registration](https://github.com/assortedsphinx6/football-1v1-rl/blob/4be3f9b1c38aa904a93074b6acfce9b53e9e7501/results/m3_failure_modes/gate_c3/registration.json) at 4be3f9b: seeds 1003001001–1003001004, physical [950050000,950050032), parity 16/16, four paired replications, noise master 33165031, bootstrap seed 33165032/20k draws, rho=.90. 1,024 policy encounters +32 Rush =1,056 ≤168,960 steps, zero updates. Primary AR−white mean swept pre-release gap ≤−.50 m; safeguards added retreat ≤.10 s, wall fraction ≤.02, prevention ≥−.02. All four required, report all fixture effects and clustered intervals, reference-feasible/Rush subsets. Equal marginal fixed-time residual variance, not equal conditional actions. 1,800 s serial CPU, 512 MiB trace cap, ≥1 GiB free entry. Larger 19,200-encounter proposal deferred.
- [ ] Prespecify primary meaningful pre-release contact-gap/interception opportunity metric; report all-assigned outcomes and Rush-interceptable subset (defined by reference, not treatment), sustained actual closing speed, first contact, wall occupancy, retreat duration, cap activation, release momentum, unconditional prevention. Use paired scenario/seed clusters rather than treating nested noise draws as independent; practical suggested .25 s pursuit or .5 m gap improvement with no harmful retreat/wall/prevention trade-off to motivate training, not a magic significance cutoff. Freeze exact decision rule before new data. Null/negative or smoother-only motion weakens simple persistence hypothesis.
- [x] C3 eight synthetic checks passed per [receipt](https://github.com/assortedsphinx6/football-1v1-rl/blob/4be3f9b1c38aa904a93074b6acfce9b53e9e7501/results/m3_failure_modes/gate_c3/validation.json), 12 native stochastic actions byte-identical, 32,768 math paths lag1 white .000013/AR .900200, fixed-time variances near 1, 18 scripted encounters/24 artificial transitions; earlier JSON tuple/list failure preserved. Strict pairing/trace/geometry, mutation and bootstrap/safeguard fixtures; zero scientific interactions. Coordinator inspected run.py and analyze.py, registration and protocol; local tests not independently rerun.
- [x] C3 full empirical census completed once, [ec688b5](https://github.com/assortedsphinx6/football-1v1-rl/blob/ec688b5ebbd12372eac84a74211d97c53e51c2f5/results/m3_failure_modes/c3_scientific/HANDOFF.md), seal fe10b8b817a4aa823b0273f6b24e08276e494fbc49a74c948529d8917ef5d3e1. 1,024 policy/32 Rush encounters, 47,978 transitions (46,782+1,196), 52,921,677 trace bytes, 64.761 s, zero updates; all 1,056 trace hashes and 512 paired first actions matched per readback, bootstrap reproduced per local report. Screen FAILED: gap −.329596 m [−.448562,−.212463] vs ≤−.5; retreat −.147168 s [−.183401,−.112109] pass; wall +11.3069 pp [+9.4274,+13.2531] vs ≤+2 fail; prevention −1.5625 pp [−6.8359,+3.7109] point pass but interval includes larger harm. All fixtures increased wall time. Mean approach +.253 m/s and longest pursuit +.334 s; release speed .949→2.358 m/s, submitted command change 1.128→.349 but actual within-step velocity change .404→.398. White 85/512 saves, AR 77/512, zero I/miss both. Rush 8 I/17 S/7 G; R1 bounds 10 feasible,22 impossible,0 unresolved; each arm 0/160 feasible deployments, 0/128 Rush subset. Zero empirical bootstrap contrast not population guarantee; fixed initialized fixtures not a test of learning. [Contrasts](https://github.com/assortedsphinx6/football-1v1-rl/blob/ec688b5ebbd12372eac84a74211d97c53e51c2f5/results/m3_failure_modes/c3_scientific/contrasts.csv) · [Readback](https://github.com/assortedsphinx6/football-1v1-rl/blob/ec688b5ebbd12372eac84a74211d97c53e51c2f5/results/m3_failure_modes/c3_scientific/readback.json). No repeat, no E1 release, no rho or threshold tuning on revealed starts.

### P2 E1 — conditional SAC coherent behavior training (A23/A24; H2/H4/H8/H13)

- [ ] HOLD E1 behavior-only correlation intervention: C3 failed preregistered gate; no present authorization or evidence to justify full 8-pair budget. Original rho=0 vs .90 SAC design retained as conditional future hypothesis only; no claim that correlation cannot help training.
- [ ] Conditional candidate 8 paired training seeds ×2 arms ×409,600=6,553,600 transitions; checkpoints at fixed 20,480 grid plus 40,960/102,400/204,800/409,600; separate fresh diagnostic 200, IID 1,000, adaptive 500 candidate sizes and collision-checked allocations. Report deterministic primary fresh interception gain ≥5 pp, positive ≥6/8 (practical not significance), nonnegative mean prevention, generalization safeguard; record right-censored first training/eval and repeated-interception discovery, retention, exposure, phase-specific Q/entropy and all-seed outcomes. Seed pair is replication unit, conditional scenario uncertainty separate; no cherry-picking. Freeze final assessment before data. Optional continuation of ALL 16 arms to 819,200 (13,107,200 cumulative steps) requires new decision; preserve 409,600 fixed endpoint and disclose outcome-informed extension. Original M3 is not a matched control for changed sampling/budgets.
- [ ] Cross-device readiness with Konark: inventory hardware/backend/OS, RAM/disk, pinned dependencies/threads, small same-config timed pilot and tolerance-based independent reproduction, both arms of each seed pair on same device, balance arm order, unique ranges, isolated artifacts, immutable hashes/receipts. Historical SAC rate 614,400/2,197.42 s gives ~6.51 CPU-hours for 6.55M steps before overhead (~9.77 h at 1.5x), ideal ~2.44 h with four equal workers; not measured new runtime. Stream compact aggregates plus prespecified detailed windows, do not multiply D1 raw logging blindly. No devices or runs assigned/authorized until approval.

### P2 D2 / E2 / retention — preserve alternatives (A22/A24; H2/H3/H4)

- [x] Original D2 clipping .05→.10 candidate remains deferred: 3 paired seeds ×2×102,400=614,400 train steps, 4,200 eval encounters ≤672,000 steps, 90 min; seeds 111–113 / streams 39211–39213, train [970000000,980000000), diagnostic [950030000,950030100), fresh [950031000,950031100). Primary positive I gain all 3 and mean ≥3 pp, no mean prevention loss.
- [ ] D2 only if active advantage-signed clipping/gradient contributions, phase-specific KL/norm evidence supports mechanism; ordinary clip fraction insufficient. Do not execute both clipping and coherent PPO automatically. Preserve historical weak value prediction and nonmonotonic GAE probes; no arbitrary lambda/capacity sweep.
- [ ] E2 correlated PPO only after valid conditional latent law given previous observation/action/history, correct reconstruction under old/new parameters, tanh Jacobian, exact ratio-one, conditional entropy and KL, shuffled minibatch and saturation tests, reset at episode AND policy-update/rollout boundaries (or explicit consistent carry semantics), critic history and matched rho=0 implementation. Conditional 2D Gaussian innovation entropy decreases log(1−rho²)≈−1.66 nats at .90, unlike behavior-only SAC; disclose representation/objective effects. No external post-sampling action filter scored as independent policy.
- [x] Demo-initialized SAC v1 sealed on isolated branch at [3bbfe5b](https://github.com/assortedsphinx6/football-1v1-rl/blob/3bbfe5b607e5d70652565d91a4fd9a86f9e62777/results/m3_failure_modes/demo_init_sac/HANDOFF.md), SHA-256 653b427a978fdc2e84eb73bfd4d6c32f652055d6b53d3a2e3330346a17758e58. All 5,194 M4 split=0 greedy (3,483)/Rush (1,711) rows, outcome-blind, native 32×32 actor tanh(mean) MSE, separate Adam 2,000×128 per demo arm, 6,000 supervised updates/768,000 row draws, fresh native optimizer states, critics/targets/alpha matched, scale shared-feature drift reported. Pair seeds 1843001101–103, reset 1843001201–203, supervised 1843001301–303, distinct arm online streams 1843001401–403/1843001501–503; train [1840000000,1841000000), diag [1842000000,1842000100), fresh [1842001000,1842001100), adaptive [1842002000,1842002100). Fixed checkpoints 0/10,240/25,600/51,200/102,400; 614,400 online steps, 611,328 updates per native optimizer, 3,000 diagnostics +600 fresh +600 adaptive, ≤672,000 eval steps. Screen mean fresh interception gain ≥5 pp, positive ≥2 pairs, prevention difference ≥−2 pp. 20k conditional paired physical-start bootstrap. Five synthetic tests passed, preflight verified source/runtime/dataset; no actual fit, post-warm-up native update or football evaluation yet. [Protocol](https://github.com/assortedsphinx6/football-1v1-rl/blob/3bbfe5b607e5d70652565d91a4fd9a86f9e62777/results/m3_failure_modes/demo_init_sac/PROTOCOL.md) · [Synthetic receipt](https://github.com/assortedsphinx6/football-1v1-rl/blob/3bbfe5b607e5d70652565d91a4fd9a86f9e62777/results/m3_failure_modes/demo_init_sac/synthetic_receipt.txt) · [preflight](https://github.com/assortedsphinx6/football-1v1-rl/blob/3bbfe5b607e5d70652565d91a4fd9a86f9e62777/results/m3_failure_modes/demo_init_sac/preflight.json).
- [x] Demo-initialized SAC v1 complete and registered screen PASS at [98ef930](https://github.com/assortedsphinx6/football-1v1-rl/blob/98ef9303d850f331d132d80269579497581eab3b/results/m3_failure_modes/demo_init_scientific/HANDOFF.md). All six 102,400-step cells, 614,400 online transitions (3,072 warm-up), 611,328 updates per native optimizer, 39,124,992 replay row draws; 6,000 supervised updates/768,000 row draws, fit3.72s; eval4,200 encounters/175,087 steps (diag3,000/125,111; fresh600/24,295; adaptive600/25,681). Fresh I34→62/300 (+9.33pp conditional 95%[5.00,13.67]), prevention172→201/300 (+9.67pp[1.67,17.33]); I pair +24,+11,−7; prevention +21,+17,−9. Adaptive I28→58/300 (+10pp), prevention45→80/300 (+11.67pp). All point criteria met, third pair deteriorated. All 30 snapshot identities and warm-up matches verified per published readback. Step0 demo I21/25/21, control0/0/0; all fitted I0 at10,240 and25,600; terminal demo I23/18/14, 48/67 initial seed-start successes reappeared, 19 absent, seven outside initial sets. First train I control none/23,793/26,838 vs demo28,149/29,612/34,298. Hybrid extra data/compute, different online RNG after warm-up, conditional scenario uncertainty not seed-population CI; no proof pure online efficiency, uninterrupted retention or beating Rush. Single LaunchAgent exit0, native monotonic3608.754s, estimated incl teardown3609.73s; wall11h34m36s due to sleep; sampled RSS329,536KiB, monitor ended early, lifetime peak/CPU unknown. [Numerical results](https://github.com/assortedsphinx6/football-1v1-rl/blob/98ef9303d850f331d132d80269579497581eab3b/results/m3_failure_modes/demo_init_scientific/NUMERICAL_RESULTS.md) · [Receipt](https://github.com/assortedsphinx6/football-1v1-rl/blob/98ef9303d850f331d132d80269579497581eab3b/results/m3_failure_modes/demo_init_scientific/complete.json). No rerun or extra fitting; controlled exposure, 95/5 replay, representation and other interventions conditional.

### P1 shot-accuracy-v1 — separate strategic extension (A12/A14/A17/A24/A26; H6/H7/H9/H10/H11)

- [x] Independent design research: separate intended target and realized angular direction; theta=atan2(Y*−y_B,d)+sigma Z, Z standard Gaussian conditioned |Z|≤3, realized Y=y_B+d tan(theta), same shot speed, no post-release steering. Constant angular scale already makes endpoint spread ~d sec²(theta*) sigma; actual truncated SD slightly less. 0/2/4/8° nominal scales, 4° literature-informed sensitivity only, not fitted open-play accuracy. StatsBomb 90 eligible 1v1 attempts, 59/90 provider-defined on target and 19/90 goals, 13 central-lane; vertical/censored endpoints and unknown intent preclude directly calibrating planar miss noise or using xG as accuracy. Do not reopen M2 data pipeline. Primary paper leads: Hunter et al. (2018) doi:10.1016/j.jbiomech.2018.03.003; Baron et al. (2024) doi:10.1515/jqas-2022-0107; verify original covariance units before calling 4° empirical. Real football pursuit evidence does not prove simulator dominance.
- [x] Shot accuracy v1 implemented and published on isolated research-shot-accuracy-v1, [6276ee0](https://github.com/assortedsphinx6/football-1v1-rl/blob/6276ee0c954f88e7d13d76df6950c4bcafe8b1e7/results/shot_accuracy_v1/HANDOFF.md), one commit above frozen 2752761; 8 changed files, only 4 additive lines to branch-local base env (default hook None). Separate execution target maps intended theta to theta+sigma Z, truncated normal |Z|<=3, PCG64 [physical_id,0x53415631], common per-ID draw only on noisy release, exact original 0° path. Preserve realized target in field_crossing, original reward/actuator/obs/action. Forward support and release timing retained. Coordinator reviewed model, env diff and trace, no independent execution.
- [x] Mechanical evidence: 52 passing checks reported in 3.06s, independent frozen-Git-object parity for all 3 opponents, common draws, pre-release prefixes, ties, post/sideline/horizon, fractional contact, shot-fixed counterfactual and fake-run accounting. Fixture 10m depth intended +3.40m, +6° error realized +4.616m; contact +1 but no-contact replay miss. [Tests](https://github.com/assortedsphinx6/football-1v1-rl/blob/6276ee0c954f88e7d13d76df6950c4bcafe8b1e7/tests/test_shot_accuracy.py) · [Pilot tests](https://github.com/assortedsphinx6/football-1v1-rl/blob/6276ee0c954f88e7d13d76df6950c4bcafe8b1e7/tests/test_shot_accuracy_pilot.py). No empirical pilot/training, full historical suite not rerun.
- [x] Shot accuracy v1 registered pilot complete once at [9104693](https://github.com/assortedsphinx6/football-1v1-rl/blob/9104693520d1662bfd62630b3cb2f2f41f8e37a3/results/shot_accuracy_v1/empirical/HANDOFF.md): 640 distinct starts, 4,608 encounters, 194,212 steps, 24.999 s runner/25.528 s invocation, 3,321,217 trace bytes (349,255 gzip), no truncations/retries/updates. Original 512 adaptive primary IDs; Rush prevention 230→377/512 (44.92→73.63%), Angle 0→211/512 (0→41.21%), interaction −12.50 pp with paired 95% interval [−17.77,−7.23] fully below −5 pp; q counts −1:128,0:320,+1:64, ±2:0. Rush retains +32.42 pp lead at 4°. Active-defense relative change accounts for 36 of 64 net contrast counts, natural misses/off-target contacts 28; accounting decomposition not causal mediation. Rush I unchanged 138, S92→89, C27 M123 G135 at4°; Angle I0 S33 M178 G301; shot-fixed goals saved89/33, all27 off-target contacts would miss; adaptive stationary ghost M169 G343. Prespecified 128-ID subset 2/4/8° interactions −10.94/−13.28/−28.91 pp; 64-ID controls direct +1.56 [−10.94,+14.06], dribbling −10.94 [−21.88,0]. Registered scope consumed; no rerun or tuning; no learned-policy or adaptive timing inference, engineered sigma not calibration. [Summary](https://github.com/assortedsphinx6/football-1v1-rl/blob/9104693520d1662bfd62630b3cb2f2f41f8e37a3/results/shot_accuracy_v1/empirical/summary.json) · [Receipt](https://github.com/assortedsphinx6/football-1v1-rl/blob/9104693520d1662bfd62630b3cb2f2f41f8e37a3/results/shot_accuracy_v1/empirical/receipt.json). Coordinator independently checked published counts/contrast arithmetic and commit diff, did not rerun local simulator or bootstrap. Fresh replication or timing requires separate approval.
- [x] Reported all-assigned G/I/S/C/M/T, conditional on-target and resolved save rates, active defense, actual shot-fixed no-contact counterfactual and stationary ghost/empty-goal references in 24 cells. Distinguish contact reward from goals saved, intercepted counterfactual unknown, selection by release and adaptive target. No evidence of ranking reversal or holding forcing earlier release under mandatory timing.
- [ ] Only if accuracy-only study informative: risk-aware aim under same uncertainty separately (original maximum static clearance may over-target posts); separate bounded adaptive release when contact imminent (pre-step separation/closing, candidate TTC .5 s, .3–.7 sensitivity, not optimal policy), 2×2 execution-noise × timing with unchanged physics. Early release may favor Rush by forcing worse shots; optimal-stopping framing. No joint feint/noise/timing until isolated effects and activation established; later A4 vs A1/paired feint×noise interaction and possible 2×2 accuracy×exploration training remain deferred. New stochastic demos/BC/IQL training separate; original M4 remains untouched.

- [ ] Proposed bridge (Central 02, separate branch off accepted shot accuracy source, immutable six final actor checkpoints from 98ef930): no-learning 0°/4° matched deployment, all 3 control/demo pairs + Rush/Angle/stationary contact-disabled reference. Candidate 128 adaptive +64 direct +64 dribbling new IDs =256 starts ×9 policies ×2 scales=4,608 encounters ≤737,280 steps. Primary adaptive change in equal-pair demo-minus-control prevention advantage under noise (difference-in-differences); report at-scale gains and active-defense / natural-miss / off-target contact accounting, on-target and shot-fixed saves, separate opponent strata, pre-release interception identity per policy across scales. All seeds retained, no tuning on earlier banks. Conditional physical-start intervals; training-seed uncertainty distinct. Freeze exact new namespace, source/checkpoint hashes, limits and decision interpretation before owner release. Fixed-policy robustness, not training under noise.
- [ ] Proposed Reactive Release v1 (existing shot-accuracy chat, new branch/worktree): 2×2 fixed versus pressure-triggered earlier release ×0°/4° error; 256 new adaptive starts ×Rush/Angle/contact-disabled stationary reference ×4 conditions=3,072 encounters ≤491,520 steps suggested. Use only pre-step relative position/velocity, no current keeper action, mandatory release and initial-contact precedence preserved. Candidate depth ≤14m and positive relative closing with predicted time to reach ≤.5s (define exact formula and edge cases before data), no reaction to future realized error, exact fixed timing parity both scales, no feints/risk-aware aim. Primary three-way interaction in Rush−Angle prevention gap (timing×noise×keeper); report constituent differences, triggered releases, depth, interceptions, momentum, natural misses/active defense and shot-fixed counterfactuals; ghost reference depends on aim AND timing. Materiality ±5pp descriptive, no required ranking reversal. Use distinct new namespace from bridge and prior pilots, register and synthetic-validate before separate owner release. No automatic empirical work or additional training.

## 4. Mohzak — separate strategic workstream (A15/A16/A17)

- [x] Gate A design authenticated; pre-step opt-in seam, five matched arms and six keepers, fixed aim and release/event contract. Section 6 accepted at mechanical evidence level: 15/15 tests, 24 resets, 529 steps, exact default parity and fixed-action A1 interception versus A2/A4 goals in hand-set fixture. Does not establish bait-induced response or superiority of reactive timing.
- [x] Section 7 preparation published at 08e4280: [readiness](https://github.com/assortedsphinx6/football-1v1-rl/blob/08e4280a5cf782e66bd45d0d0e6045d63b7922d4/results/reactive_feint_v1/SECTION_7_READINESS.md), [seal](https://github.com/assortedsphinx6/football-1v1-rl/blob/08e4280a5cf782e66bd45d0d0e6045d63b7922d4/results/reactive_feint_v1/section_7_seal.json). Six synthetic tests, manufactured 6,000-row summary and 315 archived transitions audited per handoff; zero additional simulator calls. Seal SHA-256 0e081a7e869769e1b5f29eca503efc3e46c9e932a9652875ae8f008311c0ea6c; assignment cd1bfd2b641bb1f9d028f3a1c1f906f2bcf1efaaed89dfe3e905452d6bd20422. Branch one commit/seven added files after mechanical delivery; detailed runner audit and owner release still pending.
- [ ] NEXT: review actual sealed runner and latest namespaces (including D1 smoke); reconcile owner-reported separate Feint completion before opening [940000000,940000200). If unused and approved, Section 7 6,000 assignments = 200 IDs × 5 arms × 6 keepers, ≤960,000 transitions, 160/reset, exclusive output and fail closed. Preserve A0/A1/A2/A3/A4, seed-tagged sign/random keeper, thresholds and planned 10k bootstrap. A4 bait≥40/200 each pursuit keeper, switches≥20/200 at least one, ≥half pooled actual opposite movement, legal A1 Rush release, ≥2 trigger ages/counts and complete valid assignments. No tuning/extra IDs.
- [ ] Review ITT A4−A2 Rush primary, A4−A1/A3, A1−A0 matched induction (k_b+6 both still possession; preexisting momentum and lost pairs disclosed), Rush/cautious interaction, actual opposite duration/displacement/net signed movement, cap incidence/realized velocity, trigger age/expiry/pass/release interruption, release geometry and longitudinal timing confound. At 6 m/s full +.35→−.35 reversal takes ~.525 s, .30 s eligibility may yield tiny opposite movement; switch not proof of evasion. A4 complete-rule effect is not pure causal deception. Accept negative activation or performance results.
- [ ] Section 8 only after independent pilot acceptance and separate owner release: 400 fresh IDs [940001000,940001400), 12,000 encounters ≤1,920,000 steps, unchanged controls/thresholds, no score-based selection. Preserve raw trace/figures/receipts and presentation relevance. No new learned attacker or frozen main merge.
- [x] Calibration presentation package posted on separate branch at [92b973a](https://github.com/assortedsphinx6/football-1v1-rl/commit/92b973a7182371c6cea29e20764a6aa5f7f1c75d) (editable slides/plot data/handoff/references inventoried; visual/terms review pending).
- [ ] P0 verify calibration slides, empirical vs engineered parameter claims, source terms/credit/logo and integrate accepted visuals into deck. No duplicate calibration work.

## 5. Presentation, team, repository and reproduction tasks (P0 unless noted)

- [ ] Confirm all four speakers, shared deck, final figure and slide owners, transitions, integrated 10-minute budget and 5-minute Q&A. Proposed allocations in meeting brief are not confirmed assignments. Konark's original QA is reported complete; portability and hardware-readiness tasks are separate proposed follow-ups.
- [x] Konark A18 Windows QA reported: 144 current tests, 109 historical tests, all 7 notebooks ran, M1 smoke and all 5 M2 baseline results matched, 300 demonstration episodes byte-identical, reserved-bank audit across 37 files and README arithmetic reconciled. These are teammate-reported, not independently authenticated; full M3 training reproduction not established.
- [x] Konark published independent Windows QA [fc0a7a1](https://github.com/assortedsphinx6/football-1v1-rl/blob/fc0a7a15ecc8e0a86e52678477d8de9df2644b9a/docs/qa/konark_reproduction.md) (one doc-only commit on main baseline). Default clone121 pass/23 fail (20 CRLF config hashes,3 setuptools); after LF and setuptools80.9.0,144 pass/1 advisory in29s; older pinned109 pass. Seven notebooks, bounded M1/M2 smokes only; M1 PPO34/128, M2 baseline35/29/81/75/56 reproduced, bank audit37 ledgers, 300 M4 demo replay byte-identical, M4 final read-only arithmetic pass. M4 fit init-hash verifier failed; static private checkpoint path failed; M3 verifiers blocked. No long retraining/new final or held-out accesses. Published report reviewed, raw logs and platform rerun not independently authenticated. B1 gradient rotation contradicts interpreting near-uniform weights as immaterial; historical PPO discovery and SAC2 final interceptions qualify report language.
- [ ] NEXT QA fixes on separate branch: prioritize D1–D4 (.gitattributes LF with binary protections and no accepted byte changes, explicit runtime setuptools80.9.0 setup, Windows kernel/venv instructions, notebook05 ignored output and network/525MB notice); review D5/D6 portable verification with exact saved checkpoint/dataset identities and separate platform-dependent checks, D7/D8 stale documentation. Report raw test evidence, inspect M4 historical ZIP clean-checkout dependency; no silent tolerances/skip, no new official training/evaluation or main merge. Owner review before integration.
- [ ] Harley A27 presentation contribution, confirm offline/B1 or agreed alternative. Historical independent offline readiness assignment was superseded by completed M4, not a missing mandatory implementation. Historical introductory/reference visuals absorbed by coordinator/owner; do not wait for duplicate work. Verify actual material delivery.
- [ ] Prepare editable reference-versus-enhanced geometry schematic, 14-field observation/2D action/reward, actuator and release/event rules, calibration funnel and reach sensitivity. Explicitly separate empirical estimates, typical motion proxies and assumptions; no fitted starts, acceleration/reach maxima or realistic-ground-shot claim.
- [ ] Prepare official M3 all-seed learning curves, final IID/adaptive outcome and prevention comparisons, interception vs save composition, sample/compute fairness, historical PPO discovery/retention and SAC deterioration. B2 matched pursuit figure with command units and row weighting; B1 gradient angles, ESS and phase-specific critic errors; BC/IQL paired effects and mixture reference. Use existing official figures and [evidence index](https://github.com/assortedsphinx6/football-1v1-rl/blob/b6fb0ab3cd763fdac49714888c4f4a35c50b6602/results/m3_failure_modes/PRESENTATION_EVIDENCE.md), no fabricated data. Select main vs backup; C1 v1 stopped; v2 replay, C1/C2 fresh and R1-A exploratory analysis must be labeled separately. Use only reviewed evidence; deck must not depend on optional extensions.
- [ ] Verify every slide number/axis/denominator, training seed versus fixed-policy scenario uncertainty, times and compute counts, distinction between logged temperature and entropy, conditional save versus prevention and matched vs separate opponent banks. Cite official sources; no universal algorithm ranking, no claim rush always optimal, no unproven cause or equivalence.
- [ ] Complete primary reference/literature citations (IITK attribution and license; PPO Schulman et al.; SAC Haarnoja et al.; IQL Kostrikov et al.; BC/course concepts; SB3/Gymnasium; StatsBomb and Metrica terms/logo/credit). Verify actual original papers rather than treating analogous settings as directly comparable. Preserve private course material, no unauthorized redistribution.
- [ ] Prepare one short authentic illustrative trajectory/replay if useful; label source and historical versus official evidence. Any new trajectory generation requires independent nonreserved approval; no synthetic claim of recorded results.
- [ ] Gate E: independently synthesize every H1–H15 and A01–A34, completed/negative/blocked/deferred/unresolved status, compare alternative explanations, evidence limitations and next scientific decisions. Report known M4 clean-checkout defect honestly.
- [ ] Freeze accepted supplementary evidence and deck (target Dec 6, team/owner to confirm); presentation must not wait on optional experiments. Reconcile meeting brief/evidence index when accepted evidence changes; preserve one register and pinned links.
- [ ] Sunday Dec 6 full timed rehearsal and Q&A, all four members; test presentation device, file/figure readability, backup materials and speaker handoffs.
- [ ] Monday Dec 7 3 PM presentation and required slide submission per course guidance; confirm submission.
- [ ] Synchronize stale ChatGPT Project Markdown uploads with approved GitHub docs; GitHub remains authoritative. Verify exact current README/AGENTS/PROJECT_SCOPE/TODO links/status when owner approves docs integration, without changing scope or data.
- [ ] P2 final repository hygiene after core work: human-readable README, notebook sequence, reproducibility instructions, licenses, attribution, teammate contributions, ignored scratch cleanup (preserve failed runs/evidence and immutable backups), private data/course protection. No branch deletion/force push or public release without approval.
- [ ] P2 independent clean-machine/clean-checkout setup and tests (Konark's narrowed QA is separate), authenticate reported Windows reproduction; optional independent Sandbox B reload/calibration reproduction only if needed. Log platform/backend versions and outcomes; distinguish numerical from byte parity.
- [ ] P2 M4 collection portability repair: unconditional historical action-sandbox ZIP in offline_collect.py not tracked in clean checkout. All 25 consumed members match existing archived evidence; accepted dataset/fits unaffected. Separately version a portable reconstruction with exact inventory/hash parity and tests, no re-collection or silent changes to frozen science. Preserve evidence of failure.
- [ ] P2 reproducibility cleanup: retain owner archives and restore aliases (already authenticated), consider compact public-safe evidence/source archive, exact commands, checkpoint and RNG provenance, trace/figure inventory. Do not delete original backups or assume missing interim artifacts are recoverable. Empty historical training log limits independent elapsed wall-clock reconstruction.

## 6. Complete A01–A34 current crosswalk (one row per existing action)

| ID | Current disposition | Completed evidence / remaining decision |
|---|---|---|
| A01 | Complete; preserve | M3 checkpoint/ledger/manifests/notebooks/backup receipts; maintain integrity |
| A02 | Complete; preserve | M4 frozen dataset, exclusions, split, provenance |
| A03 | Complete | Six M4 fits, pairing, counters, endpoint set |
| A04 | Complete | M4 evaluation, notebook, integration and backup |
| A05 | Complete audit; defect open | Gate A accepted, clean-checkout portability repair deferred |
| A06 | D1 diagnostic complete; negative rescue | +2.50 pp mean, one negative seed; entropy pressure changed, causal historical explanation unresolved |
| A07 | Complete static probes | B1/B2 fixed-state and gradient results accepted; no optimizer or historical causal proof |
| A08 | C2/C3 complete, deployment evidence | C2 stochastic PPO pursuit reduction; C3 initialized SAC correlation improves persistence but fails physical screen; D2 conditional |
| A09 | Partial; actual retention/exposure evidence | Two single D1 discoveries, one lost despite replay exposure, one late with unknown retention; conditional exposure diagnostic |
| A10 | Partial; R1 proposed | Actuator/observation audit, exact grid reachability, release momentum and history candidate |
| A11 | Historical work complete; extensions deferred | Sparse/discount audit, potential shaping mixed, adapted distance rejected; asymmetric reward/gamma untested |
| A12 | Fresh comparison complete | C1 v1 stopped; v2 technical reproduction and fresh assessment passed; R1-A opportunity census published |
| A13 | Empirical complete; presentation pending | Calibration limitations, reach/dt sensitivity; source terms/attribution and independent reproduction |
| A14 | Deferred | Additional controlled physical sensitivity only if useful |
| A15 | Complete design/mechanical review | Mohzak Gate A and Section 6 accepted at mechanical evidence level |
| A16 | Sealed pilot pending | Section 6 passed, Section 7 synthetic/readback prepared; owner namespace/release, pilot/fresh open |
| A17 | Shot accuracy v1 pilot complete | Material −12.50 pp Rush advantage reduction, Rush still leads; adaptive timing/risk-aware aim/feint interactions separate |
| A18 | Independent Windows QA report accepted within scope | 144 tests after workarounds; bounded reproduction and data replay; D1–D8 portability fixes pending, no full M3 retraining |
| A19 | Partial | Reference fixtures and source comparison complete; citation/license/narrative and optional full original learning replication |
| A20 | Fresh assessments complete | C1/C2 diagnostic and fresh passed; R1-A published, optional R1-B pending |
| A21 | D1 primary complete, negative; fresh partial closeout | All six trained, recovery passed, primary failed; five saved fresh ledgers read-only +3 pp complete-pair mean, missing sixth remains unresolved |
| A22 | Deferred; C3/SAC first | D2 clipping only if active-gradient evidence; conditional PPO needs exact history likelihood |
| A23 | Conditional plan | 8-pair matched SAC, longer budgets, hardware pairing/throughput, no allocations yet |
| A24 | Targeted interventions measured | C3 failed; hybrid demo-initialized SAC passed; shot accuracy strategic effect accepted separately; further representation/retention conditional |
| A25 | Deferred | Offline data coverage/composition/size/weighting and IQL/BC robustness |
| A26 | Deferred / rejected as core | Added mechanics, opponents, alternative frameworks/algorithms and self-play; no scope expansion by default |
| A27 | Partial; P0 | Meeting brief, evidence index, Mohzak/Harley asset branches; final integrated deck/roles/notes unconfirmed |
| A28 | Pending; P0 | Gate E synthesis, final verified claims, freeze, rehearsal, presentation/submission |
| A29 | Complete endpoint diagnostic | IQL detached-weight versus unit-gradient test accepted; historical trajectory and rank accuracy unresolved |
| A30 | Complete endpoint diagnostic | Phase-specific bound/target/critic audit accepted; approximation error cause and effect unresolved |
| A31 | Partial | Offline interception/save tradeoff and phase error evidence; causal phase weighting/closed-loop study deferred |
| A32 | Partial | Seed sensitivity documented; crossed init/row-stream/critic-seed and initial action probes deferred |
| A33 | Partial | Mixture underperformance, shared-start label conflict and row weighting documented; causal coverage/distribution-shift tests deferred |
| A34 | Complete | Archive authenticated, inventory and backup/restore copies reconciled; missing early official checkpoints/replay not assumed lost |

## 7. Deferred backlog — explicit subactions (no new IDs; no implicit release)

Retain all the following even when low priority. These elaborate existing A IDs rather than establish a parallel tracker. Some candidates are conditional or historically rejected as part of the core, not unfinished obligations. No broad sweep, additional data acquisition, retraining, or dependency/physics change without approved scientific question, version, fresh populations, primary estimand and caps.

### Learning, reward and exploration (A06–A11, A21–A24)

- [ ] H1: original-prefix reproduction only if justified by missing early snapshots/replay; fine logging at 512/2,048/4,096/8,192/12,288/16,384/20,480/30,720/40,960; step-zero and first-trough deterministic/stochastic distribution and actual replay-state evidence. Do not claim actual old history reproduced if unavailable.
- [ ] Fixed alpha versus auto, altered target entropy, reward/soft-objective scale, entropy/critic contributions and latent logstd/saturation tests as separate one-factor candidates after D1, not bundled.
- [ ] H2: physical action persistence/lag correlations, near misses, minimum distance, wall occupancy, time/depth at release, actual acceleration and direction; C2 first, then coherent exploration/gSDE/parameter noise or bounded sampled-command/heuristic feasibility if valid likelihood cannot be implemented cheaply.
- [ ] H3: PPO active signed clipping, target KL, ratio/advantage normalization, minibatch diversity, rollout length, entropy and value coefficient, actual actor/critic gradient/update/Adam moments, shared gradient cap; one factor after evidence. Historical Sandbox B and frozen lambda comparisons are already done; higher-lambda training remains untested/closed unless reauthorized.
- [ ] Critic width/architecture, activation/dead units, initialization, learning rate, output scales, precision/density stability, actor/critic balance, target critic lag/Polyak and twin-Q bias/calibration. No generic network-width/grid search: historical supervised greedy capacity evidence weakens simple capacity account.
- [ ] H4: replay residence/age/outcome/phase composition, actual sample exposure, eviction, primacy intervention/partial resets preserving replay, buffer capacity, warm-up, UTD and batch size. Separate replay effects from critic approximation and seed effects.
- [ ] H6: asymmetric concession penalty, gamma/time preference, time penalties, dense intermediate or separately justified policy-invariant shaping. Preserve mixed potential shaping and rejected distance reward; do not repeat without new objective-alignment question.
- [ ] Compare longer budgets, more independent seeds, matched interactions versus matched optimizer-row/step/compute budgets; separate measured process time from wall clock and actual optimizer steps from epoch counters.
- [ ] H13: scenario difficulty/release depth/speed/lateral geometry, reachability, opponent/phase and episode-duration stratification; paired first passage/censoring and leave-one-seed-out, clustered uncertainty, multiplicity and degenerate intervals. Use existing evidence first, register any new states.

### Cross-device training and independent reproduction (A18/A23/A32)

- [ ] Explicitly retain historical TODO instruction to run comparable timed PPO/SAC pilots including evaluation, learning stability, transition throughput and projected wall time across available machines; original per-device experiment/approval details not recovered. Current status: proposed/deferred, not silently satisfied by same-machine pilots.
- [ ] Independent clean-machine install, dependency/source hashes, deterministic fixtures/checkpoint reload/evaluation parity and optional same-config same-seed training reproduction. Record OS/CPU/accelerator/backend, threads, versions, RNG and numeric precision, actual learning curves/strategy and wall time; identical seeds need not imply bitwise equality across hardware.
- [ ] Hardware/backend benchmarking (CPU vs supported GPU/MPS/CUDA), same workload and explicit scope/pins, actual end-to-end throughput including eval. Distinguish measured hardware throughput from sample efficiency and optimizer work.
- [ ] Parallel independent training across teammates' devices, only if explicitly approved and useful; pair each control/intervention on the same machine/backend, document schedules/seed assignments, aggregate manifests and avoid interference/duplicate runs. Current C1/C2/D1 single CPU/thread caps remain binding unless amended.
- [ ] Crossed policy-initialization × scenario-stream design (online) and actor initialization × row-stream × critic seed (offline); matched initial action probes and learning/evaluation differences. Do not select favorable seed 1 retrospectively.
- [ ] Optional independent calibration extraction with exact source pins and provider terms; compare repeatability/reproduction without changing approved defaults.

### Offline data and objectives (A25/A29–A33)

- [ ] Larger demonstration dataset (historical 300→1,500 conditional idea), multiple independently generated frozen datasets, second quality mixture, greedy-only vs mixed, alternative proportions, learned-policy demonstrations; freeze splits at start/episode level, same data for BC/IQL and independent fresh evaluations.
- [ ] Uniform transition vs episode weighting, phase-balanced sampling/weights, coverage of rare pre-release contact and flight states, conflicting actions and closed-loop covariate shift. Distinguish row-weighted static diagnostic from deployment; phase-specific weighting and trajectory evaluation need separate approvals.
- [ ] IQL expectile, advantage-temperature/beta and cap sensitivity, action-ranking accuracy under common continuation, critic target/value calibration and bounded-value parameterization if justified (do not simply clip errors), alternative bounded/censored-action likelihood; compare actual learning trajectories rather than infer historical Adam updates from endpoint gradients.
- [ ] BC initialization of online learners, alternate actor/critic representation/history, dataset robustness and additional offline algorithms if separately justified. Preserve original 300-demo one-dataset result; no reselecting on revealed final outcomes.

### Strategic interaction, observations and control (A10/A12/A17/A24/A26)

- [ ] Matched discrete blind-aim comparator with same five target support; predeclare marginal probabilities and distinguish keeper dependence from changed target distribution. Not part of C1 two-arm registration.
- [ ] Rush versus hold, time-indexed reachable sets (accel/speed/walls/current velocity), goal-angle and reaction time, compare static adaptive segment clearance with dynamic reachable shot forecasts; analytical bounds not universal optimality or empirical frequency.
- [ ] Reactive Release v1: earlier/later shot timing, original proposed within-14 m eligibility, 0.5 s forecast and >0.07 m clearance advantage/threat trigger, separately review exact thresholds/ties; mandatory release and pre-step information preserved. State-dependent advance versus release and bounded lateral evasion separately isolated. Feint A15/A16 deferred as above; do not combine mechanisms uncritically.
- [ ] Additional fixed/random attacker families, opponent difficulty and generalization; conditional observations/history/recurrent policy, relative geometry, phase features, richer causal opponent features without privileged hidden aim/release/identity, symmetry-aware architecture/augmentation; reset/masking and observation semantics.
- [ ] Alternative effective actions: polar speed/direction, lateral-only or discrete actions, remove radial redundancy, action-hold/temporal commands, compare latent/submitted/projected/actual motion while respecting likelihood; no hidden replacement of frozen 2D action contract.
- [ ] Learned attacker, self-play/adversarial co-training, game-theoretic equilibrium/multi-agent methods: nonstationarity/exploitability, population design and compute; not required and not approved.

### Physical modeling, calibration and external validity (A13/A14/A26)

- [ ] One-factor heuristic-first sensitivity: reset depth/lateral position/velocity, keeper initial position, release depth/timing, dribble/shot speed, reach, speed/acceleration ratio, movement bounds and dt. Use prior 2,600-run sensitivity first; dt changes decisions per physical second and discount/time, not merely numerical convergence. No tuning to force an RL win.
- [ ] Additional event-aligned tracking datasets and SkillCorner fallback, verified ground-flight labels/speed, measured reach and acceleration, calibrated initial positions/velocities, inferred intended aim vs saved endpoint and off-target/miss process; nominal vs alternate coordinate mapping, orientation, units, timestamps, smoothing, missing height/blocked selection, real-data state/action labels. Current shot-conditioned evidence does not establish distributions or athlete maxima. No external-data RL authorization.
- [ ] Separate tackle/contact vs shot-save reach; reaction delay/action history/observation latency; horizontal dive with commitment direction, duration, reach and recovery; catch/parry, rebound/follow-up shots, stamina; finite ball radius/deflection, friction/spin/gravity, finite shot height and vertical/3D physics; additional attackers/defenders/passing/fouls/full pitch/full match. All are future scope, not frozen-environment changes.

### Reference, algorithms and non-core alternatives (A19/A26)

- [ ] Full historical IITK PPO/SAC learning replication as separately versioned positive control; Smurve legacy repair, pregenerated trajectory bank or distinct late-reversal surrogate (never call surrogate original Smurve). Preserve exact mathematical fixture reproduction already accepted.
- [ ] Additional algorithm candidates DQN, DDPG, TD3, HER, distributional critics, model-based RL/planning, random-search or other methods and additional offline algorithms; compare literature carefully, not implementation mandate.
- [ ] Alternative GRF, VMAS (GPL considerations), RoboCup/sports frameworks or alternate sports were considered but not adopted. User chose 1v1 finishing; not an active replacement. Full alternatives conversation not recovered.
- [ ] Extensive rendering, server/app, multiplayer, fantasy/full-match and flashy demos rejected as core requirements; retain only as historical non-goals/future possibilities, not pre-presentation tasks.

## 8. H1–H15 disposition for Gate E

| Hypothesis | Accepted evidence / unresolved boundary |
|---|---|
| H1 early SAC temperature/collapse | D1 failed preregistered rescue (+8.75,+2.75,−4; mean +2.5 pp), entropy pressure reduced but historical mediation unresolved |
| H2 coherent exploration | C2 pursuit reduction replicated; C3 rho=.90 increased pursuit but gap target and wall safeguard failed, zero conversions; E1 held; training effect not measured |
| H3 critic/credit/PPO | Historical weak value prediction/mixed GAE evidence, B3 no contacts; no demonstrated optimization remedy |
| H4 replay primacy | D1 rare discovery and lost behavior despite exposure; demo initialization lost all diagnostic interceptions at early checkpoints then partially recovered; retention/optimization mechanism not isolated |
| H5 action/representation/POMDP | Projection compression and reflection asymmetry observed; projection frequency insufficient; hidden information/capacity/representation causal effect open |
| H6 reward/discount | D1 entropy pressure reduced all pairs, heterogeneous pursuit; early rescue failed; termination incentive not causal proof; accuracy reward unchanged |
| H7 generalization | C1 fresh Rush −36.72 pp complete-rule effect, all eight negative; matched-support aim and accuracy separate candidates |
| H8 budgets/seed/compute | Interaction matched not compute matched; eight-pair SAC candidate and device-matched allocation conditional, no new training |
| H9 calibration | Bounded empirical checks and sensitivity complete; engineered assumptions/external validity and independent reproduction remain |
| H10 strategic interaction | R1-A 19/64 fresh interception-feasible; 295/461 conceded locally impossible from first flight, 92 feasible, 74 unknown; C1 fresh passed, feint Section 7 sealed/unexecuted |
| H11 mechanics | Future proposals documented, no default expansion |
| H12 replication/correctness | Mathematical reference/source audit accepted; Konark Windows reproduction reported; QA artifacts/portable M4 fixes pending |
| H13 confounds | C2 fixed deployment, C3 fixed random fixtures not training; D1 matched temperature primary negative; R1 local reachability limitations; preserve distinct estimands |
| H14 offline | B1 gradient rotation/phase critic errors and BC/IQL heterogeneous performance; causal interventions and dataset robustness open |
| H15 presentation | Evidence index/meeting brief ready; final deck, accurate claims, attribution, freeze, rehearsal/submission outstanding |

## 9. Historical record and change control

This update replaces stale active status with the latest controlled-batch receipts and independent design decisions, while keeping A01–A34/H1–H15 and deferred subactions. The preceding active checklist remains available at [5128ab1](https://github.com/assortedsphinx6/football-1v1-rl/blob/5128ab1ad1e680526fd70987974c5e2a31708a16/TODO.md); the original December 4 record below remains byte-for-byte intact. Historical checkboxes and old release statements are not current instructions. The new candidate R1/C3/E1/E2 and shot-accuracy labels are subactions, not renumbering or changes to the authoritative register. Research report links are user-provided shared conversations; mathematical recommendations are proposals requiring validation. The coordinator did not rerun local empirical work, verify every literature citation, or authenticate Konark's private reports; no experiments, scientific code, main or research branch changes are authorized by the TODO update. Before any stage, use its specific protocol and current owner approval; if a candidate is deferred, leave it explicitly recorded rather than silently deleting it. Update this checklist and the central register when execution evidence arrives, not by duplicating trackers.


**Late December 5 status reconciliation:** central head 4d836db is four commits ahead of b6fb0ab. Independent coordinator review checked published receipt fields, outcome counts, grouped C2 medians, R1-A certificate tallies and source logic, not every raw ledger hash/bootstrap or execution. Main, Mohzak and presentation branches unchanged; central register/final consolidated fresh handoff still pending interrupted-batch reconciliation. No new empirical authorization by this documentation update. Previous TODO snapshot [495dcc0](https://github.com/assortedsphinx6/football-1v1-rl/blob/495dcc05e3962712524d93ce3343167ab6a1586b/TODO.md).


**D1 late checkpoint reconciliation:** checked published source, compact CSVs and stopped receipt at 1179440; independently recomputed AUC, exposure totals and remaining budgets, not raw local snapshot/trace hashes or actual execution. Consolidated C1/C2/R1 register was finalized at ea9313f. Recovery and C3 are proposed only. No scientific code/experiment or main merge authorized by this TODO update.


Recovery review: 14e27e7 is one commit ahead of 1179440 with ten research/register files only. Preparation accepted at reported synthetic-evidence level. The original D1 scientific invocation remains interrupted. No launch or main integration authorized by this checklist update.


Final D1 review: published result and source/receipt accounting inspected, no local trace/OS test rerun. C3 current sealed branch reviewed, execution recommended but not authorized by this update. Original main/frozen science untouched.


C3 review: published complete census, compact contrasts and custody receipt checked; local raw traces, installed-runtime tests, and bootstrap not independently rerun. E1 stays held. Proposed demonstration initialization is a distinct hybrid extension, not authorized by this checklist update. No changes to frozen scientific baseline/main.


Review: demonstration-initialization registration, driver, analysis, synthetic fixtures and D1 fresh compact outcomes/source reviewed; bounds and budgets checked arithmetically. No independent local execution or rehash of binary data. No empirical launch or main merge authorized by this checklist update. Private machine-only reservations remain unknown.


Research integration: central register now includes accepted strategic shot accuracy and Konark QA at df31ccc4; preserve frozen M0–M4 and separate variant branches. No main merge, no new empirical release, no presentation preparation initiated. Coordinator checked published compact data and arithmetic, not independent raw artifact rerun.


Dispatch note: two independent research preparation tasks proposed for idle Codex chats, plus previously dispatched QA fixes. Pending user submission/results, no execution or merge inferred. No presentation preparation until owner requests it.

<details>
<summary>December 4 historical TODO — original text, not the live checklist</summary>

# Project TODO — The Art of the Finish

**Updated December 4, 2026 | Presentation December 7, 2026**

Single shared task tracker for humans and coding agents. [PROJECT_SCOPE.md](PROJECT_SCOPE.md) remains the binding contract; [research notes](docs/RESEARCH_NOTES.md) explain decisions. This tracker does not authorize scope expansion. Owner (@assortedsphinx6) alone maintains this file; teammates/agents report proposed updates with evidence. Update checkboxes only when there is evidence (commit, test output, executed notebook, result table or documented decision); mark deferred work explicitly, never as completed. Assign owners with the group; do not invent assignments. Keep detailed technical findings in existing notebooks and source documentation, not new scratch documents.

## Current coordination checkpoint — December 4

### M3 and M4 closure

Official M3 training and the single authorized final evaluation are complete. Coordinator 02 independently reconciled 16,500 encounters, 691,717 simulator steps, 44 outcome summaries and 132 paired-scenario intervals. Main fast-forwarded to the exact reviewed final evidence commit `0e999d2a32dafa14711877ac003fccd63ddfaa60`. The authorization for reserved access has been consumed. Further reserved access requires new owner approval. Coordinator 02 accepted the code and saved outputs of both official notebooks at `dba3a26d2de9ffe69678946cc087b7ded5d97e35`. M3 is accepted and integrated into main. M0–M4 are accepted and integrated. All original training, demonstration collection and evaluation authorizations have been consumed. The frozen scientific checkpoint is `27527610ce9f31cf62d5ba95ccd2f526e74a1114`. Presentation preparation is current; further research requires separate owner approval. [Baseline and evidence](README.md#scientific-baseline--december-4) Environment extensions require separate approval, configuration and independent evaluation. [Final verification](results/m3_final/verification.md) · [Notebook review](notebooks/review/README.md)

Coordinator 02 independently inspected all five standalone PNGs, verified their byte identity with the embedded notebook images, and confirmed the M2 archive matches the original Git blob. Codex performed fresh-kernel execution and full-page HTML/PDF rendering. Coordinator 02 reviewed the saved code and outputs without independently repeating those runs or renders.

The accepted offline dataset, six fits, final evaluation and executed notebook are complete. Preserve the dated checklists below as historical records. Coordinate presentation roles and rehearse. Scope any Gate A request separately from Mohzak’s feinting and Konark’s audit. [Reviewed research register](https://github.com/assortedsphinx6/football-1v1-rl/blob/afcdc52669d4a47c05f938c8c381318adcbd15db/docs/handoffs/m3_failure_mode_investigation.md)

### Historical training and preflight decisions

The following records describe the December 3 procedure. Its one-time execution authorization has been consumed.

- Owner-approved results commit [`0b313d9`](https://github.com/assortedsphinx6/football-1v1-rl/commit/0b313d936c8e4bb6752ef1d50a9a0fbfec022e84), training source checkpoint `b16aef38ce4bdbf63138b597cc0b4fbccd8ebab3`. [Verification report](results/m3_official/verification.md), [learning curves](results/m3_official/learning_curves.pdf), [endpoint comparison](results/m3_official/endpoint_comparison.pdf). All 26 evidence files approved for integration without edits. Reviewed official set SHA-256 `26a0eca2aed8835b25ed8221d8b001e2983af5c2217872890153b092b920f09a`.
- Six fixed endpoints, exactly 204,800 transitions per run; 1,228,800 total. Coordinator independently decompressed six ledgers, validated original ledger/run/config/set/provenance hashes, reconciled 34,497 rows, 6,600 development episodes, all 198 overall/opponent summaries, six partial tails, all 15 overlaps and paired prefixes. Codex local checkpoint reload/optimizer checks and seeded stream regeneration passed; coordinator did not independently reload local binaries or regenerate NumPy streams. PDF bytes retrieved, pages not visually reviewed. Empty training log limits independent elapsed-wall-time verification; recorded interval clocks reconcile. No protocol deviation found in inspected evidence.
- Development only: PPO endpoints 51/43/45%, mean 46.33% ± 4.16 pp; SAC 53/66/52%, mean 57.00% ± 7.81 pp (sample SD); normalized AUC .3873/.4497; paired SAC advantages 2/23/7 pp. Greedy 81%, rush 75%; all learned endpoints below both. SAC seed 1 recorded 464 training interceptions and 15 endpoint interceptions; PPO endpoints zero. No causal attribution or independent generalization claim. Fixed endpoints retained, no extra tuning.
- Historical one-time authorization (consumed): evaluate the six reviewed checkpoint policies and all five heuristics on the frozen banks (500 direct, 500 dribbling, 500 adaptive encounters per policy; 16,500 total). Use `football_rl.official final` with reviewed set digest and fresh `artifacts/m3-official-v1/final-01` output. No training, selection, source/config change or alternate bank. Preserve any failed attempt; stop/report before retry. Verify final ledger and manifests before accepting conclusions. Notebook completion was still pending at that checkpoint.
- Owner-provided independent M4 research assessment accepted for planning only. Candidate 300-episode mixed BC/IQL design and possible paired demonstration scenarios remain proposals, not frozen settings. Await teammate handoffs until Dec 4; do not make them blockers for M3. Preserve pre-test design reasoning; no M4 choices based on reserved M3 outcomes. M4 remains tabled, not canceled.

Reviewed branch [24d091c](https://github.com/assortedsphinx6/football-1v1-rl/commit/24d091c351859e7309b30624e0f3a243a1e277d2), tested implementation [69250f4](https://github.com/assortedsphinx6/football-1v1-rl/commit/69250f42f985821fedf6433878417c04a140204d). [Preflight handoff](docs/handoffs/m3_preflight.md), [verification manifest](results/m3_preflight/manifest.json), [frozen config](configs/m3_official.json). Owner expressly approved integration into main based on 115a60260e3e9a7061dbe4bf836fee25e407da4b, preserving all three teammate handoffs and historical evidence. Merge preserves exact reviewed M3 blobs; only current governance/status and this tracker are reconciled. No branch deletion or force push.

- Config ID `m3-official-v1`; SHA-256 `ad054ab63c9de8fc16b48281a61e4786447e6248c821c9b41655764d706d6644`. Unchanged approved pitch, 14-field observations, 2D bounded actions, sparse reward, gamma .99, B3 PPO (TransformedPPO/TransformedPolicy/LatentRolloutBuffer, GAE .95) and existing sparse SAC, all five unchanged heuristics.
- Fresh policy seeds 0/1/2 paired with scenario-stream seeds 38101/38102/38103 across methods; 204,800 actual training transitions each, 1,228,800 total; CPU, one Torch thread, fixed endpoint. Uniform training IDs sampled with replacement; audit realized overlap rather than assert disjoint streams.
- Deterministic development evaluation on existing 100 scenarios at 0 and every 20,480 transitions (11 points per run). Final protocol fixed: common 500 direct, 500 dribbling and 500 adaptive encounters per policy, random heuristic seed 3901; the one-time final access applied only to the frozen M3 set. Report prevention/outcomes, conditional saves, returns, truncations, normalized curve area, actual optimizer steps and separate clocks, across-seed variation and generalization gap. No best-checkpoint selection.
- Codex reported 115 passed / 0 failed / 0 skipped (one historical wrapper advisory), 11 pinned dependencies and pip check, both environment checkers, two exactly 4,096-transition smoke runs at policy/stream 907/38199, zero reserved attempts, 56/56 reload action parity each, unchanged RNG/parameter fingerprints across six dev passes. PPO 160 Adam steps; SAC 3,584 each actor/critic/temperature. Coordinator independently inspected source, reconciled all 782 ledger rows and hashes, checked paired smoke scenario IDs and uploaded checkpoint hashes/tensors/counters. Preflight runtime tests/training/full SB3 inference remain Codex-reported, not independently rerun. Official training outcomes are recorded above.
- Before final execution verify clean checkout, imported package source, frozen config hash and reviewed set digest. Use fresh artifact directory and one serial worker; preserve failures and completed artifacts. No automatic resume; stop/report on interruption. Use only the reviewed final runner; all six checkpoint identities, hashes, development summaries and overlaps have been reviewed as documented above.
- Independent Konark QA, Harley offline readiness/introductory assets and Mohzak calibration/extension-design handoffs remain pending acceptance/delivery and non-blocking absent a concrete validity defect. No duplicate M3 preparation task.

Earlier M2, preflight and Coordinator 01 records below are historical checkpoints; any statements that freeze, official training or final evaluation were not yet authorized are superseded by this current gate, not retroactive changes to historical evidence.

### Historical M2 integration checkpoint

M2 accepted and integrated by explicit owner approval on December 3. Training merge [da32877](https://github.com/assortedsphinx6/football-1v1-rl/commit/da328778791388cd6f1ad95737ec6216472bc525); calibration merge [3b81395](https://github.com/assortedsphinx6/football-1v1-rl/commit/3b813953ae37b1a74d0754a6c243dd03eb230903) (integrated implementation checkpoint). Both are true two-parent merge commits created via explicit Git trees, not PRs. The only overlapping change was README.md; latest main version retained. All 105 tracked file blobs and modes independently compared against expected union: pre-merge main 22bbc7f35c8dca74883c497e4c068600494a88d3, 80 non-README training delta paths from 61d81bd, exactly two calibration files from 89367a9. No deletions, no unexpected files, governance/CODEOWNERS and historical evidence preserved. Main advanced by non-force expected-head update only after verifying both merge trees and parents. No branch deletion, source modification beyond reviewed merges, fresh test execution, official training or held-out evaluation performed. M0/M1/M2 complete at the development and integration level; approved unchanged physical parameters, B3 PPO, existing sparse SAC, common sparse reward/gamma .99, GAE .95. Official configuration freeze and training authorization remain open. Exploratory tuning closed. Independent diagnostic ZIP remains owner-held; preserve it. Master Coordinator 01 retirement handover prepared below; Coordinator 02 takes over freeze/M3/M4/presentation.

Protect M3 (official PPO/SAC and generalization) and the Dec 4 M4 feasibility gate. Aim to resolve M2 and calibration today, then freeze and launch official training as soon as approved. Dec 5 results freeze/slides, Dec 6 rehearsal, Dec 7 presentation at 3 PM (10 minutes + 5 minutes Q&A; all teammates participate). Do not extend exploratory tuning at the expense of E1/E2. A defensible negative PPO result is acceptable. Mohzak completed empirical calibration on December 3; reviewed [89367a9](https://github.com/assortedsphinx6/football-1v1-rl/commit/89367a9bedb4168ff569aceae57e87646e943779). Recommend retaining all physical defaults, pending owner approval; no source changes or integration yet. Remaining teammate ownership and clean-checkout reproduction remain open. Transfer the complete tracker, evidence, pending work and exact integrated SHA to Master Coordinator 02 at the M2 integration checkpoint, or use the emergency transition below if context capacity/reliability becomes a blocker earlier.

### December 3 owner-approved development decisions

The owner explicitly approved the following after the Sandbox B and independent PPO diagnostic reviews. This closes exploratory PPO tuning, but is **not** M2 integration approval, final physical parameter approval, a frozen official experiment configuration, or authorization for official training/evaluation.

- [x] Select B3 exactly as tested in `m2-optimization-v1` at reviewed commit `61d81bd`: A2 transformed Gaussian with stored latent action and corrected likelihood, actor/critic 128×128 each, rollout 2,048, minibatch 256, 10 epochs, learning rate .0003, ratio clip .05, transformed entropy .01, target KL .03, value coefficient .5, gradient norm cap .5. Retain GAE lambda .95 and gamma .99. Preserve all other tested settings; do not infer B3 is optimal or that any individual ingredient caused the gain.
- [x] Close further exploratory PPO tuning. Do not delegate or launch an additional lambda sandbox; reopen only upon concrete validity defect and explicit owner approval. GAE intervention was not tested; retain diagnostic uncertainty.
- [x] Retain the existing sparse SAC recipe (32×32, twin critics, learning rate .0003, replay 100,000, learning starts 512, batch 64, tau .005, train frequency 1, gradient steps 1, automatic entropy coefficient and target entropy, target update interval 1, gamma .99), with shared sparse terminal reward and gamma .99. No reward or physics changes to favor an algorithm. Potential shaping not adopted; adapted IITK terminal-distance reward rejected.
- [x] Preserve the existing stylized 2D environment and all five heuristics, including unchanged greedy. Final physical parameter sign-off is explicitly conditional on Mohzak's calibration follow-up. No defenders, additional reactive timing, new physics, or reward variants in the primary experiment. Any later extension requires a separate scientific rationale, owner approval, version and independent evaluation bank; do not modify the primary task after seeing final outcomes to manufacture RL superiority.
- [x] Prioritize official generalization (M3 mandatory). Independent direct/dribbling scenario evaluation and reserved adaptive opponent evaluation after freeze; no final/held-out access for tuning. Report absolute prevention and generalization gaps with uncertainty and retain negative results. Greedy may remain stronger; no practical RL advantage claimed unless supported by official evidence.
- [x] Retain conditional BC/IQL (M4), decide at December 4 feasibility gate; no implementation/training authorization yet.

Subsequent owner decision (December 3): accepted Mohzak's calibration deliverables and limitations, approved all existing physical parameters unchanged, accepted reviewed M2 implementation/results, authorized both merges, requested verified integration and retirement handover. These four approvals are complete. Official configuration freeze remains separate: exact executable config IDs, independent seeds/streams, matched budget, evaluation counts/schedule, fixed checkpoint rule, regression checks and explicit official-run authorization. No official training initiated.

## Master milestone tracker (December 3 checkpoint)

This is the consolidated coordination view, maintained alongside the detailed evidence/checklists below in this same file. [x] means completed/delivered at the stated validation level; [ ] means open. **In progress** and **optional/deferred** are labeled explicitly. A delivered development artifact is not an integrated or official result. If a summary checkbox conflicts with the detailed evidence, resolve the discrepancy against the evidence before updating either. Update both views at each substantive checkpoint; do not create a second tracker.

### M0 — Original IIT Kanpur replication
- [x] Reference repository/report audit
- [x] Independent mathematical implementation
- [x] Original acceleration/movement rules
- [x] Original terminal-event fixtures
- [x] Executed reference notebook
- [x] Attribution and limitations
- [x] M0 accepted and integrated
- [ ] Optional/deferred: full historical PPO learning replication (not required)

### M1 — Enhanced environment
- [x] Shared 2D ground-shot simulator
- [x] Randomized encounter initialization
- [x] Bounded keeper speed and acceleration
- [x] Independent ball flight and swept collision
- [x] Observation/action interface
- [x] Terminal rewards/outcomes
- [x] Physics regression tests
- [x] Gymnasium and SB3 environment checks
- [x] Football visualization/replay
- [x] Initial heuristic baselines
- [x] PPO smoke training and checkpoint reload
- [x] End-to-end notebook execution
- [x] M1 accepted and integrated

### M2 — Environment and online learning readiness
- [x] Direct attacker
- [x] Sinusoidal dribbling attacker
- [x] Held-out adaptive attacker implemented (not officially evaluated)
- [x] Stationary goalkeeper
- [x] Random goalkeeper
- [x] Greedy pursuit goalkeeper
- [x] Aggressive rush goalkeeper
- [x] Angle-aware goalkeeper
- [x] Independent scenario banks
- [x] PPO/SAC training infrastructure
- [x] Multi-seed short pilots
- [x] Extended sparse pilots at seeds 17 and 23
- [x] Learning failure and behavioral diagnostics
- [x] Successful SAC learning replicated across two seeds
- [x] Potential-based shaping sandbox
- [x] Training-buffer/reward correctness audits
- [x] M1 backward compatibility
- [x] Sandbox A PPO action distributions
- [x] Sandbox A IITK-inspired terminal reward
- [x] Coordinator review through 18b8708
- [x] Sandbox B eight new optimization runs delivered (61d81bd)
- [x] Sandbox B full handoff and coordinator source/numerical audit (runtime tests/reloads reported by Codex, not independently rerun)
- [x] Independent PPO research report
- [x] Independent actor-capacity and reflection-symmetry diagnostics delivered and reviewed
- [x] Independent frozen-policy GAE and critic analysis delivered and reviewed
- [x] Reconcile Sandbox B and independent findings (B3, unchanged lambda; owner approved)
- [x] Decision: further targeted GAE training deferred/not authorized; exploratory tuning closed by owner (not an executed experiment)
- [ ] Optional/deferred: asymmetric goal penalty
- [x] Select B3 as PPO candidate (owner approved; frozen for M3)
- [x] M2 owner acceptance and integration (3b81395)

### Parallel calibration workstream
- [x] Literature investigation
- [x] Provisional recommendations
- [x] Mohzak assigned and delivered empirical execution
- [x] Executed 05_data_calibration.ipynb
- [x] StatsBomb extraction
- [x] Shot release depth/lateral offset/radial distance/angle
- [x] Shot outcomes and endpoint analysis
- [x] Goalkeeper shot-time positioning
- [x] Bounded Metrica movement and planar ball-speed sanity checks
- [x] Physical parameter sensitivity checks
- [x] Coordinator source and aggregate review
- [x] Recommendation to retain current physical parameters (not approval)
- [x] Mohzak follow-up on four limitations received/reviewed (same-author clean rerun reported)
- [ ] Optional: independent reproduction by a different investigator if feasible (Mohzak's clean same-author rerun reported complete; not a prerequisite for M2 acceptance)
- [ ] Source/licensing/attribution verification
- [x] Owner physical parameter approval (all values unchanged)
- [x] Integrate reviewed calibration deliverables (3b81395)

### Master Coordinator 01 retirement / contingency
- [x] Remaining M2 evidence reviews complete
- [x] Calibration accepted and physical parameters approved
- [x] Record final development decisions and limitations
- [x] Integrate reviewed M2 and calibration work with owner approval
- [x] Verify integrated commit and protected documents (105/105 blobs/modes)
- [x] Prepare comprehensive Coordinator 02 handover (see retirement checkpoint below)
- [x] Owner opened Coordinator 02 and transferred coordination (successor proposal received December 3)
- [ ] Synchronize outdated ChatGPT Project Markdown uploads (GitHub main governs in the meantime)

### Final experimental configuration freeze
- [x] Unchanged physical environment approved and executable configuration verified
- [x] B3 PPO distribution/hyperparameters approved and executable configuration verified
- [x] Existing sparse SAC recipe approved and executable configuration verified
- [x] Development choice: shared sparse terminal reward approved
- [x] Development choice: shared gamma .99 approved
- [x] Exact training budget and seed selection (204,800 per cell; policy 0/1/2, streams 38101/38102/38103)
- [x] Final evaluation protocol and fixed checkpoint rule (frozen; owner authorized final execution after six-checkpoint review)
- [x] Regression checks under frozen configuration (115 passed, Codex-reported; two bounded smokes reviewed)
- [x] M3 preflight accepted and reviewed branch integrated by explicit owner approval
- [x] Explicit owner configuration freeze and authorization for six official runs
- [x] Review complete official checkpoint set and obtain separate owner authorization for reserved evaluation (December 3)

### M3 — Official online RL and generalization
- [x] Official PPO across three seeds (204,800 transitions each; verified)
- [x] Official SAC across three seeds (204,800 transitions each; verified)
- [x] Learning curves and sample-efficiency comparison (development evidence, fixed endpoints and normalized AUC)
- [x] Training time and optimizer-update comparison (recorded interval clocks, local optimizer verification; independent elapsed wall time unavailable)
- [x] Final direct-attacker evaluation
- [x] Final dribbling-attacker evaluation
- [x] Held-out adaptive-attacker evaluation
- [x] All five heuristic baseline comparisons
- [x] Saves, interceptions, misses, concessions and technical truncations
- [x] Across-seed uncertainty and generalization gaps
- [x] Executed official 02_online_learning.ipynb
- [x] Executed 03_evaluation.ipynb
- [x] Coordinator accepted the notebook evidence, figures and conclusions. M3 integration and closure complete.

### M4 — Conditional offline RL
- [ ] December 4 feasibility decision
- [ ] Mixed-quality demonstration dataset generation
- [ ] Freeze dataset, episode splits, hashes and provenance
- [ ] Behavioral cloning implementation/training
- [ ] Implicit Q-learning implementation/training
- [ ] Verify zero environment interaction during offline optimization
- [ ] Common evaluation against online policies and baselines
- [ ] Executed 04_offline_learning.ipynb or documented deferral

### Team, presentation and final delivery
- [ ] Confirm teammate acceptance: Konark assigned independent QA; Harley assigned introductory presentation assets; Mohzak requested calibration slides and attribution follow-up. Handoffs published in docs/handoffs/; responses pending.
- [ ] Independent clean-checkout reproduction if feasible
- [ ] Final results and configuration freeze
- [ ] Research figures and visual demonstrations
- [ ] Presentation narrative and slide deck
- [ ] Reference and literature attribution
- [ ] Team presentation responsibilities
- [ ] 10-minute rehearsal and 5-minute Q&A preparation
- [ ] Final repository cleanup and reproducibility review
- [ ] December 7 presentation at 3 PM and slide submission

## Supporting teammate assignments — December 3

Owner requested group delegation and repository-hosted handoffs. These supporting tasks do not authorize official experiments. Coordinator 02 owns scientific freeze, official runner/preflight, M3 training/evaluation, M4 gate and final narrative.

| Teammate | Scope | Branch | Handoff |
| --- | --- | --- | --- |
| Konark | Independent clean-checkout QA first; optional reference observation/causal-feature readiness audit | qa-konark-reproduction | [Konark QA](docs/handoffs/konark_qa_handoff.md) |
| Harley | Offline BC/IQL readiness design package and synthetic numeric fixture specifications, plus editable introductory slides and visuals | presentation-harley-assets | [Harley presentation and offline readiness](docs/handoffs/harley_presentation_handoff.md) |
| Mohzak | Calibration slides/attribution first; minimal reactive timing/evasion extension design and bounded backlog matrix | presentation-mohzak-calibration | [Mohzak calibration and design](docs/handoffs/mohzak_calibration_handoff.md) |

All three use isolated checkouts from integrated checkpoint a9b3bf9 (read current main governance), push only their own compact deliverables, return exact remote commit SHA and stop for review. No edits to simulator, tests, configs, dependency pins, historical outputs or owner governance; no merges or reserved performance evaluation. Target December 4 morning for QA and December 4 first drafts for slides. Assignments prepared for owner group message; teammate acceptance and delivery not confirmed. Independent QA is distinct from the new M3 executable preflight and is not a reason to duplicate long training or delay M3 absent a concrete validity issue.

Owner requested additional technical groundwork before teammates begin. These assignments authorize only review documents, conceptual diagrams and hand-computable synthetic fixtures; no new environment or algorithm implementation, dataset generation, training, reserved performance evaluation, or official config decisions. Harley's offline readiness is preparation for the existing conditional M4 gate, not M4 approval. Mohzak's reactive-opponent proposal is a separate future research option, not a new primary requirement. Konark's secondary feature audit is optional after QA. Do not hold up M3 or presentation for future-extension work. Coordinator 02 reviews any proposed implementation after official generalization and the Dec 4 M4 feasibility decision; explicit owner approval and distinct experiment versions/banks required. All assignments remain pending teammate acceptance/delivery.

## Coordinator 01 retirement handover — December 3 (integrated checkpoint)

M2 accepted and integrated by explicit owner approval on December 3. Training merge [da32877](https://github.com/assortedsphinx6/football-1v1-rl/commit/da328778791388cd6f1ad95737ec6216472bc525); calibration merge [3b81395](https://github.com/assortedsphinx6/football-1v1-rl/commit/3b813953ae37b1a74d0754a6c243dd03eb230903) (integrated implementation checkpoint). Both are true two-parent merge commits created via explicit Git trees, not PRs. The only overlapping change was README.md; latest main version retained. All 105 tracked file blobs and modes independently compared against expected union: pre-merge main 22bbc7f35c8dca74883c497e4c068600494a88d3, 80 non-README training delta paths from 61d81bd, exactly two calibration files from 89367a9. No deletions, no unexpected files, governance/CODEOWNERS and historical evidence preserved. Main advanced by non-force expected-head update only after verifying both merge trees and parents. No branch deletion, source modification beyond reviewed merges, fresh test execution, official training or held-out evaluation performed.

**Start Coordinator 02 here.** Do not repeat M2 experiments, audits or merges. First establish final executable M3 configuration, confirm clean-checkout test/reload preflight and budget, and request explicit owner freeze/official-run authorization. No final/held-out access before freeze. Official training has not begun. Complete M3 generalization before optional M4. The existing complete master checklist is authoritative; historical evidence below retained.

### Immediate successor work

1. Read latest main governance, actual configs and training/evaluation code. Pull main into a clean checkout (do not overwrite local checkpoint artifacts). Verify 109-test suite on integrated code; run environment checkers as appropriate, smoke/reload with distinct artifact directories and no reserved evaluation IDs. Do not repeat long M2 experiments. Verify B3 uses `TransformedPPO` and `TransformedPolicy` with correct latent rollout storage, not ordinary SB3 PPO. Ensure SAC remains original sparse recipe. Pin runtime versions and source hashes. Independent teammate QA desirable, not a full retraining prerequisite.
2. Propose exact official config(s) in a separate M3 branch for review, not training authorization. Candidate 204,800 transitions per algorithm/seed, 3 paired independent policy seeds 0/1/2 with explicit nonoverlapping new scenario-stream seeds; 100 development episodes at initialization and every 20,480 steps (multiple of 2,048), 500 final encounters per opponent per training seed, same scenario IDs for all policies/baselines. Check actual bank definitions and exact allocations; no access to final banks before owner freeze. Primary fixed final deterministic deployment; stochastic diagnostics secondary and predeclared. Record optimizer steps, actual interactions, training/eval wall time separately; no best-checkpoint cherry-picking. These budgets/seeds/counts are proposals, not approved.
3. Obtain owner approval of complete config, seeds/streams, evaluation rules and budget before official runs. Run six matched online experiments with reproducible checkpoints and logs; evaluate independent direct/dribbling and held-out adaptive attacker with all five heuristics. Report absolute prevention, save/interception/miss/truncation, conditional shot save rate, base return, across-seed mean/std, normalized curve area and generalization gap (IID minus OOD percentage points). Report uncertainty and paired scenario effects without treating episodes as independent training seeds. Do not change physics or weaken greedy to make RL win. M3 mandatory.
4. December 4 feasibility gate for conditional BC/IQL: if approved, fixed mixed-quality simulated demonstrations, episode-disjoint split, dataset hash/provenance, actual submitted Box actions, zero environment interactions during optimizer training, common evaluation. Prioritize M3; defer offline explicitly if necessary. No new mechanics or algorithms.
5. Dec 5 verified results/figures and deck; Dec 6 rehearse; Dec 7 3 PM presentation 10+5 minutes, all members participate. Mohzak calibration complete; two other teammate QA/visual-asset assignments proposed but not confirmed. Verify attribution/data terms/logo, carry all limitations into results/slides. Store independent diagnostic ZIP durably (hash below), not only temporary directory. Update stale ChatGPT Project Markdown sources from main when feasible.

### Evidence and research conclusion boundary

Development only: greedy 81%, stationary 35%, random 29%, rush 75%, angle 56%; sparse SAC 70/74%, original PPO 1/4%, selected B3 39/45% (two seeds, 102,400 steps, reused dev bank). B1 35/49% ties B3 mean 42%, B3 better worst seed/curve area; B1 demonstrates interceptions but poorer retention. No official generalization results. Small supervised diagnostic actors 75/78% with expert labels, capacity explanation weakened; not formal BC. Frozen GAE does not justify changing lambda. Potential shaping and adapted terminal-distance reward not adopted. Research aim: explain reward-only strategy discovery, sample efficiency and robustness relative to strong domain-designed controller; no claim RL superior/necessary if greedy wins. Calibration 128 matches, 90 footed open-play flagged shots, central n=13; 2,600 sensitivity encounters; same-author clean rerun reported byte-identical, no independent raw rerun. All physical defaults approved but not all empirical measurements. Details and exact limitations remain below.

## Coordinator transition / emergency recovery checkpoint

**Planned retirement reached.** M2 integration verified. Both planned and early handover are valid; the emergency instructions below are historical fallback if needed. If Coordinator 01 becomes context-limited or unreliable before then, open Master Coordinator 02 immediately and carry forward every incomplete M2 task. No need to finish this chat first. Transition is not approval, merge, parameter freeze or permission to train. The successor may continue M2 review from the exact pinned evidence below.

### Durable evidence and restart points

| Evidence | Pinned reference / status |
| --- | --- |
| Integrated M2 implementation | [3b81395](https://github.com/assortedsphinx6/football-1v1-rl/commit/3b813953ae37b1a74d0754a6c243dd03eb230903); training merge [da32877](https://github.com/assortedsphinx6/football-1v1-rl/commit/da328778791388cd6f1ad95737ec6216472bc525); 105/105 blobs/modes verified |
| Governance before this checkpoint | [55aa3d9](https://github.com/assortedsphinx6/football-1v1-rl/commit/55aa3d99d0a71e8531c1afcabf8c0ca765fd071b); use latest main, not stale project uploads |
| M0/M1 integrated | PR #1, merge 3e30d261a9ac764133319a05e58d63b5bad7c6b4 |
| Initial M2 readiness | 60281b8347f10ee74b2778de6ee9de7efcbe850d |
| Extended behavior diagnostics | 6dfec52abb89f34f4f615ae59a498b58431b3a21 |
| Sparse replication/potential shaping | eb89a6d2393cf9d2344e38fee67dc97fee81bf87 |
| Sandbox A reviewed | 18b870855580e843baacbf3b0bcae3225a37ed9e |
| Sandbox B reviewed | [61d81bd](https://github.com/assortedsphinx6/football-1v1-rl/commit/61d81bd2d1df50a67ec59097177f9e754e3cbd29); source/ledger audit complete, technical acceptance and B3 selection approved, integrated |
| Calibration delivered/reviewed | [89367a9](https://github.com/assortedsphinx6/football-1v1-rl/commit/89367a9bedb4168ff569aceae57e87646e943779); Mohzak follow-up reviewed; physical approval granted, integrated |
| Independent static PPO investigation | https://chatgpt.com/share/6b11a602-7334-83ea-a889-2b8b752a1d05 |
| Original calibration research | https://chatgpt.com/share/6b1192d8-ddf4-83e9-98bf-de431200dbe5 |
| Independent runtime diagnostics | Owner-uploaded `independent-ppo-diagnostics-18b8708.zip`, SHA-256 `b4159845116bf293f5de801296a717a96ca08bd95f4fc5c401cbeab357b8dd95`; 37 inventoried artifacts verified, selected computations independently reproduced; detached clone at 18b8708; detailed findings below. ZIP not committed; retain durable owner copy. |

Repository: https://github.com/assortedsphinx6/football-1v1-rl. Training branch `phase-m2-training-readiness`; calibration branch `phase-m2-data-calibration` (based on Sandbox A, not main). Re-read current remote heads before action. Checkpoints and scratch artifacts are local/ignored; GitHub notebooks/manifests/ledgers are portable evidence, not proof that local binaries are accessible. The isolated diagnostics must not write/push to training branch. If shared chat links or local artifacts are unavailable, ask owner for the specific handoff, not a repeat of the whole project.

### Decisions to preserve
- Approved v3.1 scope, unchanged enhanced 2D ground-shot dynamics; no realism/algorithm expansion. M0/M1/M2 complete and integrated.
- Sparse terminal reward and gamma .99 leading shared candidates; potential shaping not adopted, adapted terminal-distance reward rejected for observed misalignment. Final experiment settings not frozen.
- Calibration recommends retaining every physical parameter; owner approved unchanged values and accepted documented limitations. Attribution and optional independent rerun remain open; same-author rerun does not establish independent reproduction.
- PPO improvement does not require beating SAC/greedy. Long rollouts promising; B1/B3 tied mean endpoint 42%, B3 recommended under predeclared criteria after full source/ledger review and isolated diagnostic review; retain gamma .99 and lambda .95. GAE effect on training untested; no evidence sufficient for another training sandbox. Owner approved B3, lambda .95, sparse SAC, shared sparse reward/gamma .99 and closure of tuning on December 3. Preserve environment and all heuristics; physical parameter approval and M2 integration complete; official freeze remains open. Conditional M4 retained. No further RL training authorized.
- Final and held-out banks reserved; fixed final checkpoint; do not use test outcomes to tune. Protect M3 generalization and the Dec 4 offline feasibility gate. M4 conditional; deadline Dec 7 at 3 PM.

### Emergency bootstrap instructions for Coordinator 02
Read current main PROJECT_SCOPE.md, AGENTS.md, TODO.md, README.md, docs/RESEARCH_NOTES.md and docs/REPLICATION_AUDIT.md before acting. Treat GitHub as authoritative over older ChatGPT Project attachments. Verify current branch heads and exact commits. Read the latest supplied Codex/teammate handoffs and inspect artifacts; distinguish delivered, reviewed, tested, integrated and officially evaluated. Start from the first unfinished task in this checklist; never restart completed experiments or assume an approval. Keep this TODO updated after each review. If a handoff arrives while the prior chat is unavailable, review it here and record results/limitations. Bounded diagnostics are closed and B3 owner-selected; calibration and M2 accepted and integrated. Proceed to official freeze preflight. Merge only with explicit owner approval, preserve latest main governance and all reviewed historical evidence, verify exact merge content. Then freeze settings and get explicit official training authorization. Do not make additional tuning or independent reruns hard blockers unless needed to resolve a concrete validity problem. Preserve all negative results. No background work or assumption that running sessions have completed.

### Next inputs expected from owner
- [x] Sandbox B complete Codex handoff and validation evidence received/reviewed
- [x] Independent PPO runtime diagnostic handoff and ZIP artifacts received/reviewed
- [x] Mohzak calibration follow-up (four limitations and reported clean rerun) received/reviewed
- [x] Owner development decisions: B3, lambda .95, sparse SAC/reward, gamma .99, preserve environment/greedy, prioritize generalization, conditional BC/IQL
- [x] Owner approved calibration, physical parameters and M2 integration; merged and verified
- [x] Owner approved M3 preflight, integration, configuration freeze and six official training runs
- [x] Separate owner decision after six-checkpoint review: final IID/adaptive evaluation (executed once and independently reviewed December 3)
- [ ] Confirm teammate acceptance and receive branch handoffs (Konark QA, Harley presentation assets, Mohzak calibration slides/attribution)

At each new handoff, update this checkpoint and the relevant detailed section before beginning another major task. If context becomes constrained, the owner can open Coordinator 02 and paste the bootstrap instructions immediately. The successor inherits the open tasks, not an assumption that M2 is finished.

## Completed setup
- [x] Create private GitHub repository, shared scope and coding-agent instructions.
- [x] Invite teammates (acceptance not independently verified).
- [x] Audit pinned IIT Kanpur reference and record probes in docs/REPLICATION_AUDIT.md.
- [x] Complete web-assisted design review and consolidate research notes.
- [x] Approve staged enhanced 2D ground-shot direction; freeze scope breadth.

## M0/M1 — First complete, demonstrable prototype (accepted and integrated)
- [x] Synchronize local audit branch with latest main without losing uncommitted work or creating duplicate audit files.
- [ ] Agree workstream owners; use shared package and notebook sequence.
- [x] Create local isolated Python environment, install and record tested dependency pins and reproducible commands.
- [x] Independently implement minimal reference dynamics; reproduce step 88 stationary save, step 90 goal and simultaneous goal/contact fixture, acceleration/reversal tests.
- [x] Execute 00_reference.ipynb with explanations, actual fixtures and trajectory plots.
- [x] Implement enhanced ground-shot encounter: randomized reset, direct dribble, one shot, two-dimensional keeper, finite goal, swept collision and chronological terminal events.
- [x] Validate action/observation contract, seed replay, symmetry, bounds, speed/acceleration, shot release, contact, goal/miss, horizon, and rendering parity; run Gymnasium/SB3 checkers.
- [x] Implement stationary/random/greedy baselines and empty-goal sanity check; inspect actual outcomes for trivial strategies or broken geometry.
- [x] Provide a clear football pitch visualization and replay of a complete encounter showing ball, keeper, attacker and terminal outcome. A static trajectory and a lightweight animation/replay in the notebook are sufficient; no separate app or GUI.
- [x] Run short PPO smoke training, save/reload policy and evaluate on independent scenarios; report actual steps, runtime and outcomes, not convergence claims.
- [x] Execute 01_football_end_to_end.ipynb from a fresh kernel with detailed Markdown, real outputs and understandable examples. Demonstrate heuristic and learned policies.
- [x] Coordinator remote code/results review: no critical M1 blockers found; recommend integration.
- [x] Owner accepted M0/M1 on December 1; integrated via [PR #1](https://github.com/assortedsphinx6/football-1v1-rl/pull/1), merge commit `3e30d261a9ac764133319a05e58d63b5bad7c6b4`. Verified all 26 tracked file blobs against expected branch versions, including protected governance and latest TODO. M2 may proceed in coordinated workstreams; full training still gated by calibration/config freeze and timed pilots.


### M1 review findings — December 1, 2026

Evidence: [reviewed commit 210347f](https://github.com/assortedsphinx6/football-1v1-rl/commit/210347fc6393a9a9e3b2c975d54969dddf7f8a45), [episode records](https://github.com/assortedsphinx6/football-1v1-rl/blob/210347fc6393a9a9e3b2c975d54969dddf7f8a45/results/m1_episodes.csv), [run manifest](https://github.com/assortedsphinx6/football-1v1-rl/blob/210347fc6393a9a9e3b2c975d54969dddf7f8a45/results/m1_smoke.json). Reviewed implementation is now integrated in main via PR #1. Coordinator inspected source, test definitions, notebook outputs and independently recalculated all 768 policy–scenario records; all aggregates matched. Codex reported 66 passing tests and fresh-kernel execution of both notebooks; coordinator has not independently rerun them. No critical blocker identified. Owner acceptance and integration completed; no independent rerun of Python tests during merge.

| Keeper | Goals conceded | Shot saves | Pre-shot interceptions | Prevention (128 common scenarios) |
| --- | ---: | ---: | ---: | ---: |
| Stationary | 96 | 32 | 0 | 25.0% |
| Random | 94 | 34 | 0 | 26.6% |
| Greedy | 32 | 75 | 21 | 75.0% |
| PPO smoke | 94 | 34 | 0 | 26.6% |

All 512 evaluation encounters resolved; zero misses/truncations. Empty-goal development control: 64/64 goals. Greedy conditional shot save rate 75/107 = 70.1%. PPO seed 17, 4096 actual transitions, reported 1.442 s CPU training (excludes evaluation), 97 completed training episodes; 45 actions matched after reload. The smoke run validates the pipeline, not convergence or multi-seed performance. Random and PPO had identical totals but different paired outcomes: 24 only PPO, 24 only random, 10 both, 70 neither. No recorded training scenario IDs overlapped development/evaluation IDs.

| Finding | Follow-up / decision |
| --- | --- |
| Direct attacker always aims inside goal; zero misses are structural, not proof of realistic accuracy | Calibration: review target/miss distribution and keep empty-goal sanity fixture valid for the defined opponent |
| Greedy 75% prevention leaves room for improvement but is not an optimality bound | M2: add rush and angle-aware keeper and test for dominant strategies |
| Only direct attacker implemented | M2: add dribbler and predeclared held-out adaptive attacker |
| Physical parameters provisional | Calibration decision before experiment freeze |
| Hidden shot aim/release parameters imply partial observability | Explicitly disclose; no recurrence or extra observation features by default |
| M1 notebook instantiates current PitchConfig defaults and writes fixed m1_* output paths | M2: pin M1 configuration and safeguard historical outputs before changing defaults |
| SAC runtime unmeasured | M2: timed PPO/SAC pilots with evaluation, then choose actual matched budgets |
| Enhanced exact legal-goal/contact tie goes to goal; contact/non-goal-exit tie goes to contact | Coordinator accepts documented tested convention; retain regression tests |
| Replay selected first evaluation scenario in advance and conceded | Preserve honest replay selection; add clearly labeled illustrative successful examples if useful, not as performance evidence |
| Original reference fixtures matched step 88/90; no verified historical SAC score | Do not claim full historical learning replication |


**M1 exit:** A working, explainable, end-to-end demo suitable for showing someone the simulator and initial learning pipeline, not yet the finished research presentation or evidence of converged learning.

## Parameter calibration — parallel task, BEFORE M2 official configuration freeze
**Execution owner: Mohzak (December 3; delivered, coordinator reviewed).** [Calibration commit 89367a9](https://github.com/assortedsphinx6/football-1v1-rl/commit/89367a9bedb4168ff569aceae57e87646e943779) on `phase-m2-data-calibration`, directly based on `18b8708`, adds only [executed notebook](https://github.com/assortedsphinx6/football-1v1-rl/blob/89367a9bedb4168ff569aceae57e87646e943779/notebooks/05_data_calibration.ipynb) and [aggregate manifest](https://github.com/assortedsphinx6/football-1v1-rl/blob/89367a9bedb4168ff569aceae57e87646e943779/results/m2_data_calibration.json). No simulator/training/governance edits. Final parameter approval granted and integration completed.
**Intent:** attempt credible empirical calibration where data are readily available; numerical sanity checks and justified final values are required even if empirical calibration is infeasible. Do not block M1 or tune against held-out opponents. Use one optional 05_data_calibration.ipynb, keep raw data ignored, cite source/version/license and record sample sizes, missingness, units, filtering, limitations, plots and any resulting parameter changes. No separate data pipeline unless essential. Decide before official training whether to adopt calibrated values or retain documented engineering assumptions.

- [x] Document public data access, pinned snapshots, source hashes, license links and attribution in executed analysis: [StatsBomb](https://github.com/hudl/open-data), [Metrica](https://github.com/metrica-sports/sample-data); SkillCorner only if needed.
- [x] Count usable 1v1 shot events, missing freeze frames and available shot/keeper locations. Check attacking direction, pitch coordinate conversion to meters, sample selection and representativeness.
- [x] Estimate shot distance, lateral position, shooting angle and shot-end location distributions; distinguish shot-time snapshots from dribble starting positions. Do not infer one from the other without supporting tracking.
- [x] Estimate goalkeeper position/depth and lateral offset at shot time; use tracking before shots if available for initial position. Do not conflate shot-time and reset distributions.
- [x] Estimate attacker approach/dribbling speeds and keeper speeds from suitable time-stamped tracking; handle smoothing, missing frames, outliers and sample selection. Estimate acceleration only if temporal resolution and noise allow.
- [x] Investigate ground-shot speed using time-resolved ball tracking with verified units/timestamps and enough usable shots. If inadequate, retain a labeled literature-informed or provisional range.
- [x] Review effective keeper reach/interception radius and movement bounds against available evidence and geometry. A circular effective reach is a model assumption, not measured anatomical radius.
- [x] Validate pitch segment dimensions, official goal width, simulation step, dribble deadline and safety horizon; numerical sensitivity/geometry checks rather than pretending these are fitted athlete parameters.
- [x] Review shot timing/release distance, aim distribution and miss assumptions; use data where support exists, otherwise label policy design choices. M1 direct attacker always aims on target: zero misses are expected. If adding off-target shots, distinguish attacker error from actual goalkeeper saves and adapt empty-goal checks to known on-target fixtures.
- [x] Compare every proposed parameter against scope defaults; record source, method, sample count, evidence strength, chosen value/range and justification. Document any unsupported parameters explicitly. Do not claim empirical calibration merely because data were downloaded.
- [x] Run development-only baseline sanity and sensitivity checks with proposed final parameters; inspect rushing, angle coverage, interception vs goal/miss, and timestep sensitivity. Do not choose parameters to force RL to win.
- [x] Calibration accepted; owner approves unchanged physical values.
- [x] Freeze exact official configuration before training; common environment for online/offline comparison. Any later physical change requires separate version/runs.

### Parameter inventory to resolve
| Parameter | Current scope v3 default | Evidence/validation target |
| --- | --- | --- |
| Goal width | 7.32 m | Official IFAB dimension; already sourced, verify simulator geometry |
| Modeled pitch | 25 x 24 m | Modeling choice, document boundaries |
| Attacker start | 14–20 m from goal; y ±5 m | Tracking before encounter; do not substitute shot locations |
| Keeper start | (23.5,0), at rest | Pre-encounter tracking, otherwise declared reset simplification |
| Keeper movement bounds | x [13,24.5], y ±12 m | Geometric/game-design validation |
| Dribble speed | 3–6 m/s | Tracking speed distribution |
| Keeper speed | 4.5 m/s max | Tracking speed distribution and limits |
| Keeper acceleration | 8 m/s² max | Tracking/literature only if reliable, otherwise assumption |
| Effective reach | 0.7 m | Geometry/literature-informed sensitivity, not direct fit |
| Ground shot speed | 15–25 m/s | Time-resolved ball tracking or credible literature |
| Release distance | 8–12 m | Shot events, conditional on encounter definition |
| Shot target | y ±3.4 m | Shot end locations and goal-plane mapping where supported |
| dt | 0.05 s | Numerical accuracy and swept-collision tests |
| Dribble/total horizon | 5 s / 8 s | Termination/flight-time validation |

Reaction delay, dive reach/commitment/recovery and vertical ball parameters are **deferred**, not current calibration tasks. If any are later approved, define and validate them before training that environment variant.


### December 2 independent research reconciliation (historical; empirical follow-up delivered December 3)

- [x] Receive independent literature/data-access investigation and provisional parameter recommendation table.
- [x] Mohzak created and executed notebooks/05_data_calibration.ipynb from the research methodology and shared checklist. The prior referenced notebook was unavailable and is superseded by this actual deliverable.

Owner supplied an independent literature/data-access report. It recommends largely retaining provisional parameters, with highest-priority empirical work on one-on-one shot release geometry, outcome and keeper release positions. Raw data execution was blocked in the original research environment; Mohzak subsequently completed extraction and numerical checks. The original draft notebook was unavailable. Do not describe the literature report itself as executed empirical evidence. Verify primary sources, license/attribution and version before presentation.

- [x] Execute bounded StatsBomb analysis on a predeclared competition/season sample, version the input snapshot, audit matches/shots/one-on-one annotation and freeze-frame missingness. Separate open-play footed/ground-relevant subsets and document uncertain height/technique rather than treating all shots as ground shots. Compute longitudinal goal-line depth (the simulator release threshold), radial distance and lateral position separately. Stratify endpoints by outcome; do not equate saved/blocked endpoints with intended aim or observed miss rates with a latent unforced-miss probability. Shot-only data exclude pre-shot interceptions and are conditional on release; do not fit all reset scenarios or prevention rates to them.
- [x] If practical, run a small Metrica movement sanity check; report eligible sequences, smoothing sensitivity and failure to identify onset if applicable. Do not expand into large tracking pipelines. If data unavailable/insufficient, document fallback rather than delay official training.
- [x] Reconcile literature-informed speed scales with actual evidence; 4.5 m/s keeper cap, 8 m/s² acceleration, 0.7 m effective reach and initial conditions remain model choices, not measured constants. Preserve 7.32 m goal width; no broader mechanics. Compare recommended values independently of learner scores.

### December 3 empirical calibration delivery and coordinator review

Evidence: [89367a9](https://github.com/assortedsphinx6/football-1v1-rl/commit/89367a9bedb4168ff569aceae57e87646e943779), [05_data_calibration.ipynb](https://github.com/assortedsphinx6/football-1v1-rl/blob/89367a9bedb4168ff569aceae57e87646e943779/notebooks/05_data_calibration.ipynb), [m2_data_calibration.json](https://github.com/assortedsphinx6/football-1v1-rl/blob/89367a9bedb4168ff569aceae57e87646e943779/results/m2_data_calibration.json). Pinned simulator `18b8708`; scope snapshot `27423f2`. Notebook has 16 cells, 9 executed code cells and no saved execution errors; reported computation 9.34 s (not a measured cold-download runtime). Coordinator inspected extraction, tracking and sensitivity code, reconciled aggregate counts, confirmed recommendation equals the existing pitch and verified the two-file change. No independent raw-data extraction or simulator rerun by coordinator.

**StatsBomb:** complete 2022 men's and 2023 women's World Cup match lists, 64 each; pinned revision `4b73468fc5b0f1950f9f66fada70ad3a4f9327cb`. 3,172 shots (1,494/1,678); 165 one-on-one flags (85/80), all with freeze frames and unique keeper locations; 90 open-play footed shots (50/40). Flag is provider annotation, not a verified geometric definition. Nominal .9144 m/yard coordinate mapping near goal; affine 105 m longitudinal alternative also computed. All 19 goal endpoints at x=120. Outcome totals: 19 goal, 38 saved, 24 off target, 1 blocked, 1 post, 1 saved off target, 2 saved to post, 4 wayward. Endpoints are observed outcomes, not intended targets.

| Population | n | Median depth (m) | Median radial (m) | Median keeper depth (m) | Within 8–12 m |
| --- | ---: | ---: | ---: | ---: | ---: |
| Open-play footed | 90 | 8.18 | 13.65 | 2.74 | 37/90 |
| Within modeled segment | 62 | 8.64 | 12.44 | 4.25 | 30/62 |
| Central lane (abs lateral ≤5 m) | 13 | 10.24 | 10.97 | 5.85 | 6/13 |
| Normal technique and endpoint height ≤0.30 m | 24 | 9.28 | 13.33 | 3.75 | 13/24 |

All eligible shots: median absolute lateral offset 10.65 m, goal-mouth angle 18.80 degrees. Central-lane shot-time geometry is more relevant to the stylized encounter but sample small; low endpoint does not verify ground-only flight.

**Metrica:** pinned revision `e706dd506b360d69d9d123d5b8026e7294b13996`, two matches, 25 Hz, assumed 105×68 m. 48 shots screened; 17 eligible keeper clips, 16 shooter tracks after screening, 6 near-ball shooter clips. Five-frame smoothing yields median clip-median near-ball shooter speed 3.41 m/s, maximum observed smoothed keeper speed 4.40 m/s; 11-frame smoothing also reported. Keeper depth median 1.78 m at fixed −1.08 s, not encounter reset. 14 planar flight proxies, median 20.48 m/s; zero verified ground-only flight clips. No estimated acceleration cap. These are plausibility checks, not population capability estimates.

**Numerical checks:** development IDs [910000000,910000100), 2,600 encounters, 114,165 transitions, reported 4.50 s simulator computation. No routine misses or truncations. Empty-goal control 100/100 goals at each tested setting. Post equality, swept contact, forced horizon and deadline-release fixtures verified by notebook. Baseline stationary/random/greedy/rush/angle prevention 35/29/81/75/56%, exact agreement with earlier development results.

| Keeper | dt .025 s | dt .05 s | dt .10 s | reach .5 m | reach .7 m | reach .9 m |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stationary | 36% | 35% | 35% | 30% | 35% | 41% |
| Greedy | 83% | 81% | 79% | 67% | 81% | 88% |
| Rush | 77% | 75% | 78% | 69% | 75% | 85% |
| Angle | 58% | 56% | 54% | 43% | 56% | 67% |

Timestep tests change decision frequency as well as discretization; not a proof of continuous-time convergence. Reach is a consequential modeling assumption and must be disclosed. Random keeper intentionally excluded from perturbations because draw frequency changes. No RL performance-based calibration or held-out tuning.

**Recommendation:** retain every scope v3.1 physical parameter, including 8–12 m release depth, 0.05 s timestep and 0.7 m effective reach, without changing simulator code. Empirical checks support a bounded stylized central encounter, not representative real match prevention or full biomechanical validation. Keep all previous learning results valid for the unchanged physics. Owner approved recommendation and calibration integration December 3; official configuration freeze remains pending.

#### Remaining calibration limitations / verification checklist

Mohzak's December 3 follow-up received and reviewed: he reports an empty-data-directory rerun with all 137 pinned source files downloaded/hash-verified and all nine code cells executed in a fresh kernel; regenerated JSON byte-identical. Coordinator confirmed the manifest contains 131 StatsBomb and 6 Metrica source hashes, that nondeterministic elapsed time is excluded from the written manifest, and the reported geometry/limitations agree with the committed notebook/manifest. No new branch commit (still 89367a9); clean rerun evidence is teammate-reported, not independently executed or log-verified by coordinator. Same-author repeatability is established as reported, not independent reproduction. Nominal/affine median release depth 8.18/7.83 m (n=90), central lane 10.24/9.80 m (n=13); small conversion differences do not justify changing the controlled 8–12 m release range. Shot-conditioned selection excludes pre-shot interceptions. Reset conditions, 8 m/s² acceleration and 0.7 m effective reach remain modeling assumptions. Recommend retaining all existing physical defaults. Calibration review complete; independent rerun optional and presentation attribution/limitations still to be checked. Explicit owner physical approval granted December 3.

- [x] Mohzak reports a clean rerun from empty data directory, downloading/verifying 137 pinned source files, executing nine code cells and reproducing JSON byte-for-byte. Coordinator verified manifest hash inventory and reported statistics, not the downloads or fresh execution.
- [ ] Optional independent rerun by a different investigator; disclose reliance on reviewed teammate execution if not performed.
- [x] Coordinate-conversion limitation documented in notebook and manifest; overall median nominal/affine 8.18/7.83 m, central lane 10.24/9.80 m. Carry caveat into slides.
- [x] Shot-conditioned selection and central-lane n=13 documented; pre-shot interceptions excluded. Do not infer reset, intended aim, unforced miss probability or whole-encounter outcomes from shot events.
- [x] Reset conditions, maximum acceleration (8 m/s²), interception radius (0.7 m) documented as assumptions; tracking cannot establish capability bounds or ground-only speed; reach sensitivity material.
- [ ] Carry all calibration caveats (repeatability boundary, nominal scale, conditional selection, small samples, modeling assumptions and reach sensitivity) into final results/slides.
- [ ] Verify primary-source citations, data-use terms and required attribution/logo before presentation/publication. Notebook includes source links and StatsBomb logo; independent terms check remains outstanding.
- [x] Owner explicitly approved every existing physical parameter unchanged; no physics changes needed.
- [x] Integrated both calibration deliverables at 3b81395, verified exact reviewed blobs, retained latest training branch and governance.

## M2 — Main experiment readiness (accepted and integrated; M3 configuration now frozen)

Completed implementation items below are supported by the reviewed branch and now integrated into main. Repeat regression checks after any calibration/reward change.
- [x] Preserve M1 reproducibility: explicitly load its frozen pitch configuration (from the recorded manifest or a versioned config), retain smoke settings and pinned historical commit, and prevent M2 runs from overwriting m1_* records/notebooks or checkpoint paths. Use explicit run IDs/config IDs for new experiments. Verify the old notebook still works or document replaying the pinned commit if interfaces change.
- [x] Treat the already inspected M1 development/evaluation banks (IDs 1000–1063 and 10000–10127) as development evidence, not untouched final test data. Allocate fresh disjoint training, validation, final in-distribution and held-out scenario banks; predeclare opponent mixture/IDs and confirm no overlap in manifests. Keep evaluation policy RNG separate from scenario RNG.
- [x] Document partial observability (hidden release distance, shot speed/target and later attacker parameters) and confirm every learned/heuristic policy sees only permitted observation information, not scenario IDs or future actions. Preserve the 14-field interface unless owner approves a change.
- [x] Rerun regression suite and both environment checkers after opponent/config changes. Check calibrated parameter bounds, valid observations, no unintended dribble/shot exits or unresolved horizons, and the accepted simultaneous-event tie rules; inspect baseline rollouts before pilots.
- [ ] Have at least one teammate reproduce the setup and tests from a clean checkout if feasible; record platform/dependency differences rather than assuming portability.
- [x] Implement agreed bounded dribbling training attacker and independently specified held-out adaptive attacker (no future-action knowledge).
- [x] Implement rush and angle-aware baselines using same observation/action limits; inspect for dominant strategies.
- [x] Calibration decision complete: unchanged physical defaults approved.
- [x] Freeze executable shared dynamics, observation/action/reward, training mixture, scenario banks and config IDs before official runs.
- [x] Run comparable timed PPO and SAC pilots including evaluation; check reward learning, optimization stability, actual transition throughput and projected wall time across available machines.
- [x] Choose matched budget: 204,800 actual transitions per algorithm per seed, three paired seeds, 20,480-step checkpoints, 100 dev and 500 final encounters per opponent. Actual official counters and clocks remain to be recorded under M3.
- [x] Review pilot/preflight, verify no recorded held-out tuning and authorize six official runs.

### M2 review and learning diagnostics — December 2, 2026

Evidence: [readiness commit 60281b8](https://github.com/assortedsphinx6/football-1v1-rl/commit/60281b8347f10ee74b2778de6ee9de7efcbe850d), [diagnostic commit 6dfec52](https://github.com/assortedsphinx6/football-1v1-rl/commit/6dfec52abb89f34f4f615ae59a498b58431b3a21), [executed notebook](https://github.com/assortedsphinx6/football-1v1-rl/blob/6dfec52abb89f34f4f615ae59a498b58431b3a21/notebooks/02_online_learning.ipynb), [diagnostic manifest](https://github.com/assortedsphinx6/football-1v1-rl/blob/6dfec52abb89f34f4f615ae59a498b58431b3a21/results/m2_diagnostic_runs.json), [behavior report](https://github.com/assortedsphinx6/football-1v1-rl/blob/6dfec52abb89f34f4f615ae59a498b58431b3a21/results/m2_diagnostic_behavior.json). Coordinator independently reconciled 3,182 readiness records and 14,108 diagnostic records, including budgets, outcomes, bank membership and both extended seed-17 prefixes. Codex reported 87 passing tests and fresh-kernel execution; coordinator reviewed code and evidence but did not rerun Python or load local checkpoints. Three attackers implemented: direct and dribbling train; adaptive uses direct movement with current-keeper-dependent target and is held out. Five baselines; greedy 81%, rush 75%, angle 56%, stationary 35%, random 29% on common 100 development scenarios. M1 archived outputs preserved. No recorded final/held-out usage.

| Budget | Seed | PPO prevention | SAC prevention |
| --- | ---: | ---: | ---: |
| 20,480 | 17 | 22% | 1% |
| 20,480 | 23 | 27% | 31% |
| 20,480 | 41 | 40% | 18% |
| 102,400 | 17 | 1% | 70% |

No pre-shot interceptions across 2,715 completed short-pilot training episodes. Extended seed-17 SAC first training interception at transition 34,835; 135 total training interceptions, final 52 saves + 18 interceptions per 100 development encounters, approach speed +3.29 m/s versus −0.44 in short pilot. PPO retreats to goal-side wall, final training window raw Gaussian Box clipping 99.6% and advantage SD 0.024 versus 0.344 at short pilot endpoint; critic explained variance high despite poor policy. These are observed associations, not isolated causal effects. Stochastic evaluation did not rescue failing checkpoints; SAC recovered at lower temperature; observed discounted ranking agreed with unshaped prevention, changing gamma remains untested. No interface/buffer defect found in audit. Preserve all failures; no algorithm ranking from one long seed.

### Owner-approved bounded follow-up (development-only, December 2)
- [x] Replicate matched sparse PPO/SAC at 102,400 actual transitions, policy seed 23, scenario stream 27184; retain provisional pitch, original hyperparameters and development bank. Reproduce existing short prefixes. Do not change physics, reward or optimizer in this control.
- [x] Sandbox matched PPO/SAC potential shaping at the same 102,400 steps and paired seeds/configuration, using only the training reward wrapper: Phi = -min(ball–keeper distance in metres / 25, 1), r' = r + 0.99 Phi(next) - Phi(current). True terminal potential zero; preserve correct timeout bootstrapping with actual final observation and nonzero potential on technical truncation (report any). Test telescoping, reset, dynamics/observation/base-outcome parity and wrapped buffer rewards. Log base and shaped reward separately; evaluate all policies on original unshaped outcomes. Cite Ng, Harada & Russell (1999), https://wordpress.andrewng.org/index.php/publication/policy-invariance-under-reward-transformations-theory-and-application-to-reward-shaping/ . Shaping preserves discounted return ordering under stated conditions, not learning dynamics or necessarily the undiscounted prevention objective. This is a sandbox, not official adoption. One seed per condition limits inference.
- [x] Record proposed reward asymmetry (+1 save, larger negative goal) as untested alternative, not part of this sandbox. Do not combine with shaping or tune multiple variants. At gamma=1 with resolved binary outcomes it is an affine objective change, while discounting/entropy/optimization can matter.
- [x] Review extended replication and potential-shaping diagnostics; see evidence below.
- [x] Review Sandbox B and independent investigation; completed and reconciled in subsequent historical sections.
- [x] Owner accepted M2; integrated training and calibration at da32877 / 3b81395, exact 105-file tree verified, owner governance and historical evidence preserved. Coordinator 02 handover prepared; owner to open successor chat.

### December 3 — Extended replication and potential-shaping sandbox (completed, reviewed)

Evidence: [commit eb89a6d](https://github.com/assortedsphinx6/football-1v1-rl/commit/eb89a6d2393cf9d2344e38fee67dc97fee81bf87), [reward sandbox manifests and ledgers](https://github.com/assortedsphinx6/football-1v1-rl/tree/eb89a6d2393cf9d2344e38fee67dc97fee81bf87/results/m2_reward_sandbox). Coordinator reconciled 19,742 rows, 409,600 transitions and 104 scheduled evaluations; Codex reported 95 passing tests, checkpoint reloads, 23 executed notebook code cells, M1 replay parity. Coordinator did not independently rerun tests or reload local binaries.

| 102,400 transitions | Seed | PPO prevention | SAC prevention |
| --- | ---: | ---: | ---: |
| Sparse | 17 | 1% | 70% |
| Sparse | 23 | 4% | 74% |
| Potential shaping | 23 | 21% | 48% |

Seed-23 sparse prefixes reproduced. SAC first training interceptions at 34,835 and 33,658 (seeds 17/23), final saves/interceptions 52/18 and 55/19. Sparse PPO seed 23 failed via constant forward-left rather than goal-side retreat; 13 training interceptions, none at final development. Shaped PPO had 23 training and 6 final development interceptions; shaped SAC had zero training/final interceptions. Curve areas seed 23 PPO sparse/shaped 16.48/21.10%, SAC 46.04/29.92%. Telescoping residual below 4.9e-8. Retain sparse as shared candidate; potential shaping not adopted. Asymmetric concession penalty recorded but untested/deferred, not an unfinished required experiment.

### December 3 — Sandbox A (completed, coordinator reviewed; integrated)

Evidence: [commit 18b8708](https://github.com/assortedsphinx6/football-1v1-rl/commit/18b870855580e843baacbf3b0bcae3225a37ed9e), [notebook](https://github.com/assortedsphinx6/football-1v1-rl/blob/18b870855580e843baacbf3b0bcae3225a37ed9e/notebooks/02_online_learning.ipynb), [config](https://github.com/assortedsphinx6/football-1v1-rl/blob/18b870855580e843baacbf3b0bcae3225a37ed9e/configs/m2_action_sandbox.json), [result archive](https://github.com/assortedsphinx6/football-1v1-rl/tree/18b870855580e843baacbf3b0bcae3225a37ed9e/results/m2_action_sandbox). Twelve new runs, 1,228,800 transitions, 58,591 ledger rows (27,380 completed training, 11 partial, 31,200 scheduled dev episodes), 312 scheduled checkpoint summaries. Coordinator independently reconciled ledgers and reviewed source, verified uploaded archive files against Git blobs. Codex reported 106 tests passed, 16 checkpoint reloads, 28 notebook code cells executed, all 55 prior cells preserved, M1 artifacts reproduced. No independent Python test rerun or local checkpoint load by coordinator. No recorded use of final/held-out banks.

- [x] Compare PPO A0 (unbounded Gaussian + Box clip), A1 (IITK bounded Gaussian mean + Box clip), A2 (course-inspired tanh-squashed draw, corrected likelihood, stored preimage, transformed entropy). Validate sampled/stored actions, likelihood ratio, Jacobian, gradients, timeout, serialization and shared actuator.
- [x] Compare sparse and IITK-inspired terminal-distance reward across PPO variants and SAC, two paired seeds, 102,400 actual transitions, same unwrapped development bank and fixed endpoints.

| Policy/reward | Final prevention seed 17 / 23 | Curve area seed 17 / 23 (%) |
| --- | --- | --- |
| A0 sparse | 1 / 4% | 4.30 / 16.48 |
| A0 distance | 28 / 26% | 26.44 / 26.84 |
| A1 sparse | 18 / 35% | 14.44 / 19.70 |
| A1 distance | 20 / 30% | 26.20 / 28.00 |
| A2 sparse | 34 / 14% | 24.24 / 20.40 |
| A2 distance | 28 / 31% | 25.56 / 27.54 |
| SAC sparse | 70 / 74% | 41.00 / 46.04 |
| SAC distance | 42 / 46% | 29.08 / 35.52 |

A2 leads sparse PPO by curve area, A1 by mean and worst-seed final prevention; neither reliably exceeds stationary 35%. A0 raw means outside Box, final sample clipping 99.6/99.97%; A1 53.6/64.1%; A2 zero clipping but near-boundary action saturation 1.4/93.9%. A2 seed 23 first interception at 19,913, 53 training interceptions but 14% final prevention. Discovery does not guarantee retention. Low surrogate clip fractions are distinct from action clipping. The adapted IITK reward (2 exp(-3 d^2)-1, d=2|dx|/25+|dy|/12) rewards close concessions: 548/549 concessions positive across eight distance-trained policies; all eight reached goal-side wall on every final encounter, zero training/final interceptions; SAC loses 28 pp both seeds despite higher distance reward. Original IITK keeper fixed longitudinally. Reject this adapted reward for official training; retain sparse candidate. No universal ranking or isolated causal conclusion from reused dev bank and two seeds. Historical reference learning performance not replicated, only dynamics/fixtures.

### Sandbox B — bounded PPO optimization (completed, coordinator source/numerical review; integrated)

[61d81bd](https://github.com/assortedsphinx6/football-1v1-rl/commit/61d81bd2d1df50a67ec59097177f9e754e3cbd29) includes all eight run manifests/ledgers, profiles and the executed online notebook. Coordinator verified uploaded notebook Git blob SHA `a29122f98243cafde9462764c9e41e5c32ea2d3f` matches committed file, all 69 historical cells identical, 80 total cells / 33 executed code cells without saved errors. Reviewed predeclared plan at `3d7b2caf36cb9fd0363b6d97ad0d27d3de7d6630` unchanged, shared runner refactor, optimization audit, entropy integration/gradient reference and focused tests. Decompressed all eight ledgers with CRC32/ISIZE checks; reconciled 39,276 rows (18,468 completed + 8 partial training episodes, 20,800 dev episodes), 819,200 actual interactions, cumulative train steps, train/dev bank IDs, all 208 checkpoint summaries incl per-opponent counts and steps, curve areas and resolved PPO/pitch/seed/reward configs. Reconciled 46,400 recorded Adam steps and zero KL stops from manifest rollout audits, max pre-update ratio error 2.03e-6. Codex reported 109 passing tests (one Gymnasium wrapper advisory), local checkpoint hashes/reloads and archived control profile parity; coordinator did not independently execute tests/training, reload binaries or recalculate compressed SHA-256. Codex recovery found all eight complete, no active/incomplete workers, no restarts. Source/numerical review passed; no new critical implementation blocker identified. All results development only.

| Sparse PPO | Seed 17 final | Seed 23 final | Mean final | Worst final | Mean curve area |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 | 18% | 35% | 26.5% | 18% | 17.07% |
| A2 | 34% | 14% | 24% | 14% | 22.32% |
| B1 | 35% | 49% | 42% | 35% | 35.40% |
| B2 | 24% | 28% | 26% | 24% | 20.58% |
| B3 | 39% | 45% | 42% | 39% | 37.48% |
| B4 | 46% | 26% | 36% | 26% | 30.94% |

B3 recommended by Codex and provisional coordinator preference based on endpoint tie and stronger worst seed/area; no final selection. B1 seed 23 final 38 saves/11 interceptions, B3 both seeds no training/final interceptions. Entropy alone reduced saturation but did not reliably improve prevention. Longer rollout collected ~46–47 completed encounters vs ~2.9; causal mechanisms not isolated. B3 combined recipe and two reused development seeds limit causal claims. Sparse SAC 70/74%, greedy 81% remain stronger on this development bank. No official or held-out result.

Additional findings: B1 seed 23 peak 61% at 81,920; 24 lost and 12 new wins by endpoint; 44 training interceptions, first at 25,113. B3 seed 17/23 approach .86/.67 m/s, median release x 22.37/22.53, zero training interceptions. B3 stochastic prevention 27/32/37 and 23/33/37%; deterministic selection does not establish strong stochastic performance. B2 seed 23 saturation 93.9% -> 3.4%, prevention 14% -> 28%; seed 17 fell 34% -> 24%. B3 actual 4,000 Adam steps/seed vs 6,400 other arms, no target-KL stops; final KL .000434/.000410, surrogate clip .041846/.071240, critic EV .159565/.077292. Entropy integration/gradient audit reported max absolute errors 3.83e-7, 9.25e-7, 1.50e-6 and nonzero entropy gradients throughout; this is recorded diagnostic evidence, not independent runtime replay. Summed overlapping training/eval/profile process seconds 897.39/449.50/58.74; not elapsed wall clock. B1/B4 long-rollout differences and B2 isolated entropy do not prove GAE failure; B3 changes multiple parameters. Independent GAE/capacity diagnostics delivered and reviewed below; no additional RL runs authorized.

Correction to Sandbox A handoff: 36 saves + 12 interceptions in 64 historical M1 development scenarios belonged to greedy, not PPO (independently confirmed from archived `results/m1_episodes.csv`). Codex reports original/reproduced M1 PPO issued identical actions and obtained 10 saves/0 interceptions on those same 64 scenarios; not independently reloaded. Separate historical M1 evaluation ledger PPO 34 saves/128; do not conflate the two banks. Historical files correct.

- [x] Eight Sandbox B runs delivered in committed archive; notebook summaries inspected.
- [x] Coordinator reviewed configurations, manifests, ledgers, source, notebook preservation, optimizer/entropy audit and reported checkpoint/test evidence. Technical acceptance and integration approved by owner. Independent runtime reproduction remains optional.

- [x] Delivered run archive for the prescribed eight new sparse PPO runs, from initialization, paired policy/scenario seeds 17/27183 and 23/27184, 102,400 actual transitions, evaluation every 4,096, identical provisional physics and development bank. Reuse archived A1/A2 controls. All other parameters unchanged except as listed.
 
| Setting | A2 control | B1 rollout | B2 entropy | B3 course-inspired | B4 A1 comparator |
| --- | --- | --- | --- | --- | --- |
| Distribution | A2 | A2 | A2 | A2 | A1 |
| n_steps | 128 | 2048 | 128 | 2048 | 2048 |
| Hidden layers | 32,32 | 32,32 | 32,32 | 128,128 | 32,32 |
| Epochs | 4 | 4 | 4 | 10 | 4 |
| Batch | 64 | 64 | 64 | 256 | 64 |
| Entropy coef | 0 | 0 | 0.01 | 0.01 | 0 |
| Ratio clip | 0.2 | 0.2 | 0.2 | 0.05 | 0.2 |
| Target KL | None | None | None | 0.03 | None |

Keep lr=.0003, gamma=.99, GAE lambda=.95. B2/B3 use transformed entropy, not course notebook's latent entropy. Validate entropy gradients/accuracy over encountered ranges, rollout sizes, timeout handling, actual optimizer updates incl KL early stops, checkpoint reload, ledger reconciliation and fresh-kernel append-only notebook. B3 is a combined recipe, not a causal single-factor test. Compare mean fixed-final prevention first, worst seed, curve area, behavior and simplicity as supporting criteria; no best-checkpoint cherry-picking. No additional training variants, official runs, final banks or offline RL authorized. Report all failures, commit development branch only and stop for review.

### Independent PPO root-cause investigation (static report and runtime diagnostics received; coordinator review complete)

- [x] Obtain independent source/course/literature and mathematical audit anchored at 18b8708, including original IITK and exact installed SB3 semantics. Investigate actual rollout storage, GAE/value targets and masks, repeated learn calls, RNG isolation, observation representation and expressivity, exploration/retention, actuator redundancy, reward/discount horizon, symmetry, critic quality, action saturation, optimizer/gradient behavior, comparison fairness and development selection bias. Assess whether reference positive control or supervised greedy-fit capacity probe would be informative, not required.
Independent report (December 3, owner supplied): static audit anchored at 18b8708 found no critical implementation defect, not a runtime certification. GAE and retention are plausible, not causal proof. Gaussian latent SD remains near one; small raw advantages do not imply small normalized gradients. Fixed-attacker goal timing conditional on concession is policy-independent; no delay-loss mechanism from retreat. SAC performs 101,888 actor steps vs PPO 6,400 at 102,400 interactions. Report recommends isolated capacity/symmetry and frozen-policy GAE diagnostics before any conditional single lambda intervention.

- [x] Sandbox B recovery handoff: Codex reported all eight completed before interruption; no active/incomplete workers, no restarts; archive independently reconciled.
- [x] Isolated supervised greedy capacity/symmetry probe: ~10,000 train-bank observations split by scenario, 32x32 vs 128x128 A2 actors, same supervised protocol, closed-loop dev outcomes. Diagnostic weights never initialize official agents and do not count as formal BC.
- [x] Frozen-policy GAE/critic probe: archived A2 seeds 17 and 23 (if available), ~512 stochastic training-bank diagnostic encounters per policy, lambda .95/.98/1.0 on identical trajectories, gamma .99, raw and normalized advantages, Monte Carlo residuals (not true counterfactual advantages), phase-specific critic error and gradient estimates across encounter subsets. No weight updates; completed Sandbox B checkpoint only after separate review. Separate worktree/artifacts, one Torch thread. No new RL training or further lambda intervention authorized.
- [x] Reconcile independent findings with Sandbox B: bounded diagnostic results below support retaining the B3 candidate and lambda .95, not another RL run. No claim that GAE causes failure. Owner approved this selection and closed further exploratory tuning.
- [ ] For local inspection and approved bounded diagnostics, use separate read-only/isolated Codex session; no active checkout edits/switches, process interference, artifact overwrites, remote writes, duplicate B runs or final/held-out access. Any executable source changes require isolated temporary clone/detached worktree, separate artifact paths and approval of substantial computation. No open-ended additional tuning.

### December 3 isolated PPO diagnostic handoff and coordinator review

Owner supplied `independent-ppo-diagnostics-18b8708.zip` (30,639,778 bytes; SHA-256 `b4159845116bf293f5de801296a717a96ca08bd95f4fc5c401cbeab357b8dd95`). Archive includes handoff.md, commands.md, inventory.tsv, test logs, checkpoint verification, scripts, supervised dataset/fits, frozen-experience NPZ arrays, analysis JSON, figures and final verification. Coordinator opened ZIP, checked CRC and all 37 inventory size/SHA-256 entries, inspected checkpoint/GAE scripts, independently recomputed dataset split, supervised closed-loop outcome counts, discounted returns, critic EV, full and 128-boundary GAE and subset gradient cosines from arrays. No local original checkpoint binaries in ZIP; did not independently rerun test suite, train actors, replay simulator or recompute network gradients from weights. Original package is not yet in GitHub; retain owner-controlled durable copy (not just /private/tmp) for Coordinator 02 and provide it on request. Do not initialize official agents with diagnostic fitted weights.

**Reported runtime/isolation:** detached clone pinned `18b8708`, primary checkout at `61d81bd` clean, one Torch intra/inter-op and BLAS thread, Python 3.11.4/SB3 2.7.1/Gymnasium 1.2.2/Torch 2.9.1/NumPy 2.2.6. Stages 18.87/14.65/12.69 s (checkpoint/capacity/GAE); 65 targeted tests passed in 1.71 s (log supplied). Eight checkpoints (A2 sparse, A0 distance, A1 sparse, SAC distance, each seeds 17/23) loaded and reproduced archived deterministic development records episode by episode; A2 stochastic profiles also reproduced; actor/critic/optimizer hashes unchanged, 32 local input files rehashed. No RL updates, no final/held-out access, no changes to primary checkout or remote branches reported. This is a separately executed checkpoint inference check, not full retraining or independent machine reproduction. Sandbox B's eight binaries and full 109-test suite remain verified by primary Codex, not independently rerun.

**Ledger correction:** initial checkpoint audit included final ongoing episode in completed-episode summary; corrected by filtering outcome != ongoing for completed stats, separately accounting for partial transitions. Initial membership check optimized and rerun. No modification to archived data, model weights or reported outcomes; no historical ledger rewrite. M1 greedy/PPO attribution correction already recorded under Sandbox B.

**Capacity/symmetry:** 10,051 pairs, 240 train-bank scenarios, 194 train/46 validation IDs with zero overlap (8,067/1,984 pairs), sources greedy/stationary/random 3,362/3,345/3,344. Greedy labels on all observations, actor A2 tanh mean form, Adam .001, batch 256, 50 epochs fixed endpoint; no RL fitting.

| Actor | seed | Validation MSE | Effective MSE | Dev prevention | Saves / interceptions | Approach m/s | Effective reflection L2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | — | — | — | 81% | 54 / 27 | 3.76 | 0 |
| 32x32 | 17 | .00523 | .00361 | 75% | 56 / 19 | 3.69 | .025 |
| 32x32 | 23 | .00510 | .00365 | 78% | 57 / 21 | 3.69 | .026 |
| 128x128 | 17 | .00406 | .00225 | 73% | 54 / 19 | 3.70 | .016 |
| 128x128 | 23 | .00443 | .00260 | 71% | 52 / 19 | 3.68 | .018 |

A2 RL actor effective reflection L2 .373/.555, versus small supervised .025/.026. This establishes deterministic asymmetry on probe observations, not a causal explanation. Smaller actor can express strong greedy-like behavior with existing observation; larger actor fits action labels better but does not improve closed-loop outcome. Weakens insufficient-capacity hypothesis, does not exclude optimization or other capacity effects. This diagnostic has privileged expert action labels, is not formal offline BC, not a matched online sample-efficiency comparison, and uses reused development bank.

**Frozen GAE/critic:** same 512 distinct training-bank scenarios per checkpoint, four groups of 128 balanced direct/dribbling, no overlap with archived completed/partial training scenarios reported. 22,894 and 22,297 transitions; seed 17 106 saves/406 goals, seed 23 76 saves/19 interceptions/417 goals, zero truncations. Pre-release explained variance versus realized discounted return .00356/.09089 (independently recalculated); unconditional MAE .487/.386, RMSE .657/.545. Realized stochastic continuation not true expected action advantage; low EV not by itself proof of critic defect. Full-episode lambda=1 matches realized MC residual within 7.1e-7; coordinator recursions match archived full and 128-step raw advantages within 1.3e-6. Historical training buffers/minibatches unavailable. Reconstructed boundaries: 171/178 and 172/174 split episodes at 128; 10/11 and 10/10 at 2048. Diagnostic gradient vectors estimate frozen ratio-one unclipped surrogate, not actual later PPO update directions. Reconstructed pre-release minibatch-normalized mean subset cosine (independently reproduced):

| seed | lambda .95 | lambda .98 | lambda 1 |
| --- | ---: | ---: | ---: |
| 17 | .793 | .514 | .313 |
| 23 | .378 | .419 | .243 |

Longer lambda closer to realized residual on raw advantages but no consistent stability benefit. Four subsets are conditional on two checkpoints, not independent training seeds; no bootstrap intervals. 128-step A2 reconstruction cannot establish B3 training response at 2048. No new training intervention.

**Reconciliation:** discovery/retention and useful physical exploration more plausible than a representational impossibility. A2 seed 17 rarely sustains useful approach (5% of pre-release decisions reach >=1 m/s); seed 23 often advances (87.4%) but saturates ~94% of Box draws, effective forward SD .095 versus .568 in seed 17. Critic weak realized-return prediction and asymmetry supported; causal roles inconclusive. B1 long rollout alone improves A2 endpoints/area with equal interactions/Adam steps; B2 entropy alone reduces saturation but inconsistent prevention. B3 selected provisionally by fixed-endpoint mean tie, better worst seed and curve area, not by claim that width or GAE caused improvement. Recommend B3 sparse gamma=.99, lambda=.95 as-is, no additional GAE sandbox. B3 still conservative and zero interceptions; sparse SAC 70/74% and greedy 81% beat B3 39/45% on reused development bank. No claim of superiority or generalization yet. Retain strong heuristic; do not manipulate physics or baselines to force RL win.

- [x] Verify diagnostic artifact inventory and selected calculations; document limitations.
- [x] Coordinator recommendation accepted: close exploratory PPO tuning; retain B3 candidate, unchanged lambda.
- [x] Owner explicitly approved B3 candidate, lambda .95 and no further exploratory tuning on December 3.
- [ ] Preserve owner ZIP outside ephemeral directory; make it accessible for successor and final reproducibility review. Consider a compact reviewed evidence/source archive as part of integration (no raw large arrays or fitted binaries required in Git).
- [ ] Independent clean-checkout QA of final integrated code and final config, if feasible; optional independent Sandbox B reload if local binaries available. No full development retraining required. Official M3 checkpoints must pass documented reload checks.
- [ ] Final narrative: compare reward-only learning with strong domain-designed heuristic and characterize discovery, retention, sample efficiency, and held-out robustness. If heuristic wins, report it directly. Report absolute held-out prevention alongside within-method generalization gap. Do not claim RL is necessary for this simplified task. Do not downgrade heuristic or alter dynamics after looking at outcomes. M3 remains mandatory.

### Final experimental configuration freeze (separate from implementation integration)

- [x] Owner approved unchanged physical parameters as recommended by reviewed calibration.
- [x] Verify regression checks under final executable configuration and preserve M1 historical config (Codex preflight, coordinator evidence review).
- [x] Owner approved B3 and existing sparse SAC development recipes, common sparse reward and gamma .99, unchanged environment/heuristics.
- [x] Resolve exact executable official configuration and verify approved PPO/SAC settings, shared observation/action and attacker mix before freeze.
- [x] Freeze m3-official-v1, policy seeds 0/1/2 and streams 38101/38102/38103, 204,800 actual transitions per method/seed, 100 development episodes every 20,480 steps including initialization, 500 final per opponent per policy. Fixed final checkpoint, bank membership, metrics and no final/held-out tuning.
- [x] Verify final configuration and issue explicit owner/coordinator authorization for exactly six official runs. Physics unchanged. No reserved evaluation until six-checkpoint review and separate owner approval.


## M3 — Substantive training and evaluation
- [x] Train PPO and SAC on enhanced environment using frozen m3-official-v1. Six fresh runs completed and verified, 204,800 transitions each, seeds 0/1/2; same config and pinned dependencies.
- [x] Verify complete six-checkpoint set and obtain separate owner approval for reserved evaluation (December 3; reviewed set SHA above).
- [x] Save checkpoints and compact reproducible evidence; report learning curves, recorded training/evaluation clocks and across-seed variation; retain failures. Separate training log empty; elapsed-wall-time confirmation unavailable.
- [x] Evaluate frozen final PPO/SAC policies and all five strong heuristic baselines on common independent direct and dribbling in-distribution scenarios and held-out adaptive attacker. Record goals, saves, pre-shot interceptions, misses, truncations and goal-prevention rates; conditional shot save denominator and base return. Report mean/std across independent training seeds, per-opponent results and in-distribution minus held-out gap in percentage points. Generalization is mandatory E2, not optional. Do not use final banks for selection.
- [x] Report sample efficiency versus actual transitions, wall time and actual optimizer steps separately; compare conditionally on selected configurations, not universal algorithm superiority. Verify figures and conclusions against records.
- [x] Execute 02_online_learning.ipynb and 03_evaluation.ipynb; reproduce figures from actual records.
- [ ] Optional only if capacity remains: train original IITK environment more extensively for a separate replication comparison, with separate settings/results and explicit differences. Reference fixtures/heuristic validation are required; full duplicate multi-seed training is not. Main enhanced-environment training is a core deliverable, not optional.

## M4 — Conditional extensions
- [ ] By Dec 4, decide whether BC/IQL can be completed without sacrificing M3 (tabled by owner until reconvening; independent research assessment available; no execution approved).
- [ ] If approved, freeze and hash same mixed-quality simulated demonstrations; episode-based split and recorded provenance. Record the actual Box action submitted to the environment consistently for BC/IQL (not a mixture of raw unclipped network output and effective norm-capped velocity); document the deterministic action transform and terminal/truncation fields.
- [ ] If approved, generate 300 pilot demonstrations and scale toward 1,500 only if useful. Verify frozen dataset hashes and train-only normalization; same dataset for BC/IQL.
- [ ] Train continuous BC and true IQL offline (no simulator interactions during optimization); verify true terminal mask and distinct truncations, evaluate afterward on common scenarios and compare with dataset behavior, online policies and heuristics.
- [ ] Execute 04_offline_learning.ipynb or document why E3 was deferred.
- [ ] Diving, defenders, vertical shots: explicitly deferred unless core results are complete, time permits and new scope is approved. Do not change the trained environment in place.

## Presentation and repository finish
- [ ] Dec 5: freeze verified results/configs; assemble learning curves, opponent comparison, terminal outcome breakdown, short demo and limitations.
- [ ] Verify all reported numbers against logs, actual commands, provenance and sources; distinguish reference, enhanced model, empirical calibration and synthetic experience.
- [ ] Prepare concise research narrative, slide deck, attribution, figures, demo and limitations. Distinguish reference reproduction, enhanced model, development sandboxes, empirical vs assumed parameters and official results. Assign presentation roles.
- [ ] Dec 6: rehearse 10-minute talk and 5-minute Q&A; all teammates participate.
- [ ] Dec 7: present and send slides per course guidance.
- [ ] After core work: clean repository for human readers, retain detailed reproducibility and agent instructions, remove scratch files; check teammate credit and licensing before making public.

</details>
