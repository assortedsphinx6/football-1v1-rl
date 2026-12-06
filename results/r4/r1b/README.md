# R1-B · matched interception opportunities

Rush intercepted on 19 of 20 certified feasible starts (95%). Original deterministic SAC seed 1 converted 15/20 (75%). The matched difference was **+20.0 percentage points** for Rush, with a stratified paired 95% interval of **+4.8 to +38.5 pp**. Rush intercepted all 15 starts SAC 1 converted, plus four dribbling starts. Each of the other five learned endpoints converted 0/20. The 44 remaining starts were certified impossible for a pre-release interception. All 64 had a complete recorded peer path to release. No starts had unresolved pre-release status.

| Keeper | Interceptions / 64 | Saves | Goals | Rush minus policy on feasible starts, pp [95% interval] | Mean surface gap at release, m (releases) | Conceded first-flight states, impossible / feasible / unresolved |
|---|---:|---:|---:|---|---|---|
| Rush | 19 | 35 | 10 | Reference | 3.20 (45) | 8 / 0 / 2 |
| PPO 0 | 0 | 31 | 33 | 95.0 [83.3, 100] | 5.83 (64) | 21 / 7 / 5 |
| PPO 1 | 0 | 25 | 39 | 95.0 [83.3, 100] | 6.36 (64) | 22 / 9 / 8 |
| PPO 2 | 0 | 26 | 38 | 95.0 [83.3, 100] | 6.30 (64) | 23 / 12 / 3 |
| SAC 0 | 0 | 31 | 33 | 95.0 [83.3, 100] | 8.78 (64) | 23 / 0 / 10 |
| SAC 1 | 15 | 33 | 16 | 20.0 [4.8, 38.5] | 3.33 (49) | 12 / 2 / 2 |
| SAC 2 | 0 | 23 | 41 | 95.0 [83.3, 100] | 7.47 (64) | 28 / 4 / 9 |

Of 32 direct starts, 11 admitted interception. Rush and SAC 1 each took ten. Of 32 dribbling starts, nine admitted interception. Rush took nine and SAC 1 took five. Both missed the same feasible direct start. The confidence intervals resample shared physical IDs within opponent, condition on the frozen endpoints and retain the random feasible denominator. All 20,000 replicates had at least one feasible start. The identical PPO/SAC estimates at zero interceptions share the same 20 opportunity IDs.

Across 210 conceded policy encounters, the registered first-flight analysis certified 137 impossible to save from that state, constructed alternative saves for 34 and left 39 unresolved. Earlier positioning was still under policy control. Release gaps condition on reaching release, so the underlying starts differ by policy. A direct/dribbling attacker follows an exogenous possession path here. Anticipatory oracle controls use future trajectory information unavailable to the keeper.

## Execution and verification

The separately published registration at d8dd347 binds the original six official checkpoint and reloaded-state hashes, physics, runner, bounds, external watchdog and schedule. The panel uses the frozen central C2 tensor loader and R1-A geometric bounds. Five inherited bounds tests and five hand-authored trace and tamper cases passed. Each original checkpoint and finite policy state passed authentication, and all six reloaded-state hashes remained identical after inference. The original parity-balanced namespace [950042000,950042064) is consumed.

One serial invocation, one numerical thread, 448 completed resets, 18,488 transitions, 28.61 s including readback, zero learning, misses, truncations or retries. The readback reconciled the ordered journal, state continuity, free and projected keeper motion, ball and keeper endpoints, release decisions, fractional event timing, rewards and terminal outcomes. All six full physical latents and steering parameters are recorded along with actions and exact states. The hashes and original evidence are available for read-only verification. [Registration](registration.json) · [Complete traces and receipts](evidence/) · [Per-start certificates](evidence/opportunities.json) · [Per-encounter flight witnesses](evidence/landmarks.json)

To reproduce without simulation, copy the evidence files to the registered artifacts/r4/r1b-950042000 directory in a fresh checkout of this branch, use the pinned Python environment, and run `PYTHONPATH=src python -B results/r4/r1b/run.py verify`. The verification phase reads saved trajectories and writes derived JSON. The mathematical follow-up reports any stronger certificates separately from these frozen R1-B labels.
