# Which phase explains the learned goalkeeper deficit?

**Prioritize possession positioning for these original M3 policies. Keep a causal analytical flight controller as a hybrid baseline.** On 64 matched starts, replacing the learned possession controller with Rush improved prevention by **32.55 percentage points** [21.88, 43.23]. Replacing only observed-flight control improved it by **12.76 pp** [8.85, 16.93]. The interaction was **−8.07 pp** [−13.28, −2.60]. Both phases contributed, and their effects overlapped. SAC seed 1, already close to Rush before release, had little room for either substitution.

On a separate 128-start panel, giving the possession planner the scripted path and release threshold increased interception utilization from 31/33 to 33/33. Both the causal current-observation planner and the privileged planner prevented 102/128 goals. The history planner prevented 101/128. These results distinguish physical interception opportunities from the downstream value of knowing which path the attacker will take. [Registered protocols](../wave2/PROTOCOL.md) · [All fixed-policy results](cells.csv) · [Paired intervals](contrasts.csv)

## Crossed controllers

A is the authenticated analytical Rush controller. L is the indicated original PPO or SAC endpoint in deterministic deployment. Letters specify possession, then observed flight. AA is one shared trajectory per start. Each cell below gives interceptions / saves / goals out of 64 assigned starts. There were zero misses and zero truncations in either experiment. Adding interceptions and saves gives the prevention numerator. Dividing saves by saves + goals gives conditional save rate among resolved shots.

| Frozen endpoint | LL | LA | AL | LA − LL prevention, pp | AL − LL prevention, pp | Interaction, pp |
|---|---:|---:|---:|---:|---:|---:|
| PPO 0 | 0 / 21 / 43 | 0 / 30 / 34 | 12 / 36 / 16 | +14.06 | +42.19 | −7.81 |
| PPO 1 | 0 / 19 / 45 | 0 / 31 / 33 | 12 / 36 / 16 | +18.75 | +45.31 | −12.50 |
| PPO 2 | 0 / 18 / 46 | 0 / 35 / 29 | 12 / 36 / 16 | +26.56 | +46.88 | −20.31 |
| SAC 0 | 0 / 29 / 35 | 0 / 37 / 27 | 12 / 38 / 14 | +12.50 | +32.81 | −9.38 |
| SAC 1 | 10 / 37 / 17 | 10 / 38 / 16 | 12 / 37 / 15 | +1.56 | +3.13 | +3.13 |
| SAC 2 | 1 / 34 / 29 | 1 / 36 / 27 | 12 / 39 / 13 | +3.13 | +25.00 | −1.56 |
| Shared AA | 12 / 40 / 12 | | | | | |

The larger positioning effect appeared in both attacker strata and both algorithms. The estimates below give equal weight to the fixed seeds. The 95% percentile intervals resample whole starts within attacker type, carrying every controller and seed together. They quantify start sampling for these endpoints. They do not estimate uncertainty for a new training seed.

| Population | LA − LL, pp [95%] | AL − LL, pp [95%] | AA − AL − LA + LL, pp [95%] |
|---|---:|---:|---:|
| PPO, both opponents | +19.79 [12.50, 27.60] | +44.79 [30.73, 58.33] | −13.54 [−22.92, −4.69] |
| SAC, both opponents | +5.73 [2.60, 9.38] | +20.31 [10.42, 30.21] | −2.60 [−6.25, 1.56] |
| Direct, six endpoints | +13.54 [7.81, 19.79] | +32.81 [15.63, 48.96] | −6.77 [−15.10, 2.60] |
| Dribbling, six endpoints | +11.98 [6.77, 17.71] | +32.29 [18.75, 45.31] | −9.38 [−15.63, −3.13] |

LA and LL have exactly the same possession history for each endpoint. AL and AA have exactly the same Rush possession history. All 768 byte-level prefix comparisons passed through release or the terminal step, including the hidden physical state, opponent parameters, native observation and submitted action. This isolates the observed-flight substitution. AL changes interceptions, the subset that shoots, keeper momentum and release geometry. Its contrast with LL measures that whole possession intervention. [R6 independent readback](r6_readback.json)

Of 64 starts, 16 admitted a pre-release interception and 48 were certified impossible in that phase. Rush intercepted 12/16, including 4/5 direct and 8/11 dribbling. SAC seed 1 intercepted 10/16, split 3/5 and 7/11. SAC seed 2 intercepted 1/16. The other four learners intercepted none. With Rush possession, 52 starts produced a resolved shot, 10 ended with a save on the release transition and 42 delivered a first flight observation to the controller. AA saved 40/52 released shots (76.9%), or 40/64 unconditionally. PPO 0 LL saved 21/64 released shots (32.8%). Its LA saved 30/64 (46.9%) at identical releases; its AL saved 36/52 (69.2%) on a changed risk set. A save on release belongs to the possession decision. An interception requires no flight observation.

| Possession controller | Releases / starts | Mean ball depth from goal, m | Mean keeper x, m | Mean keeper vx, m/s | Mean clearance beyond reach, m |
|---|---:|---:|---:|---:|---:|
| Rush | 52/64 | 10.35 | 18.76 | −3.97 | 3.50 |
| PPO 0 | 64/64 | 10.05 | 21.54 | −0.90 | 6.24 |
| PPO 1 | 64/64 | 10.05 | 22.07 | −0.67 | 6.75 |
| PPO 2 | 64/64 | 10.05 | 21.93 | −0.76 | 6.67 |
| SAC 0 | 64/64 | 10.05 | 24.50 | 0.00 | 9.14 |
| SAC 1 | 54/64 | 10.31 | 18.87 | −3.94 | 3.64 |
| SAC 2 | 63/64 | 10.08 | 23.21 | −0.04 | 7.82 |

The goal is at x = 25 m. Negative vx denotes movement toward the approaching attacker. The four learners with zero interceptions entered release much closer to the goal and with much less outward momentum than Rush. SAC seed 1 already occupied similar geometry to Rush. Its LA improvement was +1.56 pp [0.00, 4.69], and its AL improvement was +3.13 pp [−6.25, 12.50]. The positive mean LA effect supports using the analytical controller as a fair, causal diagnostic after flight becomes observable. The finite search still leaves open other flight controls. Mean keeper y and vy, all denominators, every seed-by-attacker cell and stratum-specific intervals are in the machine-readable tables. [Cell results](cells.csv) · [Contrasts](contrasts.csv)

## Information and physical attainability

All three diagnostics used the same legal actuator, approximate possession planning objective and native analytical flight control. Current extrapolated observed velocity. History forecast heading from two observed frames at a fixed public frequency. The privileged input supplied scripted possession speed, steering and release depth. It did not supply future shot speed or aim. Common motion ranking and causal observed-flight control keep the changed forecast identifiable. The finite candidate set, approximate wall prediction and interception-first objective limit what the oracle can achieve.

| Controller | Interceptions / feasible | Saves / released shots | Goals / starts | Prevention / starts | Release-step saves | Starts with observed flight |
|---|---:|---:|---:|---:|---:|---:|
| Current observation | 31/33 | 71/97 (73.2%) | 26/128 | 102/128 (79.7%) | 12 | 85 |
| Causal history | 32/33 | 69/96 (71.9%) | 27/128 | 101/128 (78.9%) | 12 | 84 |
| Privileged path and release | 33/33 | 69/95 (72.6%) | 26/128 | 102/128 (79.7%) | 11 | 84 |

History minus current was −0.78 pp [−4.69, 2.34]. Oracle minus current was 0.00 pp [−3.91, 4.69]. Oracle minus history was +0.78 pp [−3.13, 4.69]. All three intercepted 11/11 feasible direct opportunities. On dribbling starts they intercepted 20/22, 21/22 and 22/22 respectively. The other 95 starts were certified impossible for possession interception. Against current, the oracle converted two saves into interceptions, four goals into saves, and four saves into goals. Equal prevention concealed meaningful changes in individual outcomes. The intervals permit modest effects in either direction.

Release timing and shot direction convey different information. On the 42 AA starts with an actionable flight frame, the ball had already traveled 0.758–1.246 m during the preceding release step (mean 0.969 m). The privileged planner knew the prospective release rule but learned the direction at the same time as the causal controllers. The benefit of knowing the realized aim one decision earlier remains unestimated. The experiment quantifies what these particular planners achieved on a common panel. It gives no global upper bound on deployable or omniscient prevention. The prior first-flight certificates do give physical exclusions conditional on their saved state. Adding a possession opportunity and a flight opportunity from different release geometries would double-count incompatible counterfactuals. [Mathematical closure](../wave2_saved/README.md)

## Research disposition for the owner

| TODO action | Proposed disposition |
|---|---|
| A10, representation and reachability | Close all eight former first-flight unknowns. Among 210 historical goals, 160 were physically beyond rescue at first observed flight and 50 already had verified alternative trajectories. The new 33/33 oracle interception result demonstrates physical attainability on a different possession panel. Prioritize keeper-relative ball displacement and velocity as an invertible 14-field representation test for positioning. Retain keeper absolute channels for walls and goal geometry. These features reorganize existing information. This study did not test a representation change in learning. |
| A16, feint | Close the saved cautious–Rush motion comparison. Caps changed commands much more often than terminal outcomes. Only 3/1,000 pilot and 7/2,000 fresh start–arm pairs changed terminal labels. Preserve Mohzak's original five arms, the pilot and fresh sign difference, and the original namespace quarantine. R3 owns combined feint × timing work with R7. |
| A20, controller and information interventions | Close the two registered online-endpoint diagnostics. Prioritize possession for the original PPO policies and weaker-positioning SAC seeds. Keep the LA baseline to measure residual flight loss. The path-aware oracle saturated certified possession opportunities without an improvement in total prevention over current. The tested two-frame estimator supplies little evidence to prioritize recurrence. Richer histories, anticipatory shot direction and global optimality remain separate questions. |
| A31, phase error | The crossed intervention establishes both positioning and flight effects for six original M3 online endpoints. The corresponding causal claims for BC/IQL, phase weighting and training mechanisms remain open. Do not transfer these effect sizes to offline policies. |

The existing 2,600-encounter development sensitivity already addresses effective reach and decision timestep for baseline policies. At reach 0.5/0.7/0.9 m, Rush prevented 69/75/85 of 100 and greedy 67/81/88. At timestep 0.025/0.05/0.10 s with the original reach, Rush prevented 77/75/78 and greedy 83/81/79. Reach materially changes the available contact set. Changing timestep also changes decision frequency. Neither sweep identifies a biological parameter or the learner phase effects under other mechanics. If a later physical sensitivity receives priority, vary **keeper acceleration alone** at fixed speed, reach, release law and timestep on paired starts. Approach velocity on release and the acceleration-limited interval available for recovery make that a distinct question. There is no need to repeat the reach or timestep studies to support the present disposition. [Calibration and sensitivity evidence](https://github.com/assortedsphinx6/football-1v1-rl/blob/73c4455/results/m2_data_calibration.json)

## R3 follow-up on feint and release timing

R3 subsequently crossed Mohzak’s A2/A4 steering arms with fixed and pressure-reactive release under adaptive aim at zero shot noise. Against Rush, A4 minus A2 increased goals by 7/128 starts (+5.47 pp) with fixed timing and 6/128 (+4.69 pp) with reactive timing. The paired interaction was −0.78 pp [−7.03, +5.47]. At each timing, 84 assignments baited in each arm, with 84 A2 switches and 40 A4 switches. The interval leaves open timing effects in either direction. R3 recommends straight possession for its V2 candidate. The earlier R4 Section 8 estimate of −1 pp [−3, +1] used direct aim and remains the standalone confirmation. [R3 scientific handoff](https://github.com/assortedsphinx6/football-1v1-rl/blob/7927c6192d1ddb8b590e3dab32c30c59677e449c/results/r3_wave2/HANDOFF.md)

Across R3’s full package, the native runner exited with status 1 after 71.726 s while serializing a NumPy integer in the summary. R3 retained the 589-byte partial summary and stop receipt. Offline reconciliation recovered all 7,680 original encounters, 323,565 steps and 87 registered contrasts from saved evidence, with zero retries or fits. Those counts belong to R3. [Reconciled summary](https://github.com/assortedsphinx6/football-1v1-rl/blob/7927c6192d1ddb8b590e3dab32c30c59677e449c/results/r3_wave2/evidence/summary.json) · [Independent readback](https://github.com/assortedsphinx6/football-1v1-rl/blob/7927c6192d1ddb8b590e3dab32c30c59677e449c/results/r3_wave2/evidence/readback.json)

## Authentication and handoff

The prospective source is 7a10757f97eea0ad47b2dde93466cae9414f1723. R7 independently reproduced the native parity receipt on 22 archived prefix groups with 720 incoming possession frames and authenticated the six raw checkpoint files. Its combined reservation has SHA-256 a6477ddb177a8d266b928213994017bbb54fa2e49c7e5dd59d0a69422b1fbf20. R6 entered and released one foreground worker, verified the native receipt, counters and prefixes, and charged **28.254 of 900 seconds**, including native readback. The crossed panel completed **1,216 encounters / 47,627 transitions** and the information panel **384 / 13,799**. Total **1,600 / 61,426**, with zero updates or retries. Every assigned encounter completed. The six final tensor digests match their initial and registered values. [Reservation](r4-cross.registered.json) · [R6 readback](r6_readback.json) · [Digests and counters](receipt.json)

Each panel has its own prospective registration and lossless result archive with its own collection receipt, raw native traces, attempted/reset/step counts, landmarks, opportunity certificates, prefix hashes and analysis. The crossed ID interval is [2104000000, 2104000064) with bootstrap seed 2104500000. The information interval is [2104001000, 2104001128) with bootstrap seed 2104500001. Model weights stayed in their existing custody. [Crossed registration](../wave2/cross.registration.json) · [Crossed raw evidence](cross.tar.xz) · [Information registration](../wave2/information.registration.json) · [Information raw evidence](information.tar.xz)

The following independent publication check uses only the Python standard library. It verifies both archives and every member, checks the assignment order, decodes episode and phase accounting, and compares exact prefixes and cell outcomes. The full mode additionally reproduces the registered physical and bootstrap readbacks in temporary directories without simulator interaction. Run it in the pinned Python environment with one numerical thread.

```sh
python3 results/r4/wave2_evidence/verify_publication.py
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python results/r4/wave2_evidence/verify_publication.py --full
```
