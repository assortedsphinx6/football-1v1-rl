# The Art of the Finish — Final Project Meeting Brief

**FINM 33165 · University of Chicago · Master Coordinator 03**  
**Purpose:** Team meeting, scientific synthesis, presentation decisions and Q&A preparation.  
**Presentation:** Monday, December 7, 2026, 3 PM Chicago time · 10 minutes + 5 minutes Q&A · all four members participate.  
**Evidence cutoff:** Accepted central Gate B2, commit `534bd3cd9d6eb73c67466ae45a6e98f0444c0ded` (Coordinator 03 review, December 5). Mohzak reports completion of feinting research; the independently checked remote branch still contains the design only.

> This is a meeting decision brief, not a replacement for the consolidated research register (H1–H15, A01–A34). No new scientific authorization or speaking assignment is implied. Preserve the frozen M0–M4 baseline and distinguish accepted findings, interpretations and pending work.

## 1. Meeting agenda — decisions we actually need

| Priority | Topic | What to discuss / decide | Recommended outcome | Time |
|---|---|---|---|---:|
| P0 | Central research story | What did we learn beyond comparing RL algorithms? | Explain strategy discovery, generalization, and why learning objectives and deployed behavior differ. | 4 min |
| P0 | Online findings | How do we present PPO's weak performance, SAC's collapse/recovery and strong heuristics? | Show all seeds and both evaluation banks; do not imply a proven cause or select only SAC seed 1. | 5 min |
| P0 | Offline findings and B1 | Which mechanistic finding is worth primary-slide space? | Show near-99% ESS alongside 34–77° endpoint gradient rotations; retain phase-specific critic evidence for Q&A or one concise annotation. | 5 min |
| P0 | Mohzak's research | What was actually executed, verified and concluded? | Obtain commit, protocol, actual counts, activation, matched contrasts, uncertainty and failure evidence. Accept only after independent review. | 5 min |
| P0 | Calibration and reference attribution | What is empirically supported versus engineered? | Verify provider citations, reference authorship, coordinate conversions and limitations. No claim of realistic football physics. | 3 min |
| P0 | Presentation ownership | Who owns each section, editable figure and transition? | Confirm four speakers and one integrated deck. Assign every slide to a named owner. | 4 min |
| P1 | Remaining experiments | Is a tightly controlled paired aim-rule test worth doing before the deadline? | B2 accepted; consider C1 static registration first, then a separately approved diagnostic and assessment. Defer C2 and new training. Presentation must not depend on new runs. | 3 min |
| P0 | Closure and rehearsal | When do we freeze the deck and stop experimenting? | Agree on Sunday research cutoff and a full timed rehearsal; reserve Monday for final checks. | 3 min |

**Proposed meeting duration: 32 minutes.** Compress discussion if needed; do not compress scientific caveats out of the deck.

## 2. Primary research results — numbers everyone should know

### M3: Online RL versus heuristic policies

Goal prevention includes saves, interceptions and misses among resolved encounters. No misses or truncations occurred in the official final evaluation. IID = 1,000 starts (500 direct + 500 dribbling); adaptive = 500 separate starts. Learned-method means and SDs below are across three fixed training seeds; heuristic policies use the same evaluation IDs.

| Policy | IID prevention | Adaptive prevention | Interpretation |
|---|---:|---:|---|
| Stationary | 24.6% | 0.0% | Minimal reference |
| Random | 27.3% | 0.0% | Unstructured command baseline |
| Angle | 54.3% | 0.8% | Geometric positioning alone is vulnerable to adaptive aim |
| Greedy | 73.9% | 34.2% | Strong engineered comparator |
| Rush | **84.0%** | **42.0%** | Strongest evaluated endpoint overall |
| PPO (mean ± seed SD) | 34.17 ± 2.91% | 0.00 ± 0.00% | No final interceptions in any seed |
| SAC (mean ± seed SD) | 53.37 ± 16.73% | 10.40 ± 14.69% | Higher average prevention, substantially greater seed dispersion |
| SAC seed 1 | 72.4% | 27.2% | Descriptive best SAC seed; not an algorithm-level estimate |

| Finding | Exact evidence | Safe interpretation / question |
|---|---|---|
| SAC early deterioration | Dev scores 36/38/43% at initialization → 14/10/7% at 20,480 interactions → 53/66/52% at 204,800 | Synchronized observed deterioration and subsequent recovery; cause unresolved, true within-interval minimum unknown. |
| Temperature is not entropy | At 20,480: α ≈ .0027; inferred sampled squashed entropy .6595/.5336/.7001 nats | Last 64-row replay minibatch per seed only. Small α did not imply negligible entropy; positive differential entropy does not establish useful exploration. |
| Strategy discovery | SAC seed 1 first training interception at 33,957 completed transitions; 464 training interceptions; 103 of 136 adaptive preventions were interceptions | Pre-release interception avoids exposure to adaptive release aim. Contact counts alone do not prove purposeful pursuit. |
| Counterexample | SAC seed 2: zero training interceptions, 21 IID and 12 adaptive final interceptions | Prior directly experienced successful contact is not necessary for endpoint contact. |
| Historical PPO | A1/A2/B1/B2/B4 recorded interceptions; B3 selected using development criteria and recorded none | PPO is not inherently incapable of contact. Historical discovery, sustained motion and retention are distinct. Do not replace B3 retrospectively. |
| Capacity / credit | 32×32 supervised actors reached 75/78% on development; historical A2 pre-release value EV .00356/.09089; higher λ did not consistently improve frozen gradient agreement | Simple actor capacity alone is not a convincing explanation; poor historical value fit is real, but no universal λ remedy is established. |
| Comparison fairness | 204,800 environment interactions each; PPO 8,000 joint Adam steps vs SAC 204,288 actor steps plus critic/temperature steps; 25.536× actor-step ratio | Interaction-matched recipe comparison, not compute-matched intrinsic algorithm ranking. Three training seeds only. |

### B2: Matched-state online behavior (accepted December 5)

On identical 7,990 pre-release training observations from 240 demonstrations on 96 distinct starts (9,245 total rows), define closing command as projected desired velocity dotted with the unit keeper-to-ball direction. This is a command, not realized movement.

| Seed | PPO deterministic closing (m/s) | SAC deterministic closing (m/s) | SAC minus PPO (m/s) |
|---|---:|---:|---:|
| 0 | +0.806 | −3.549 | −4.355 |
| 1 | −0.277 | +3.559 | +3.837 |
| 2 | +0.847 | −1.291 | −2.138 |

| Meeting takeaway | Evidence | Interpretation boundary |
|---|---|---|
| Seed-specific pursuit | SAC 1 exceeds SAC 0 by 7.108 m/s and SAC 2 by 4.851 m/s; leads both in each demonstrator group; own flight mean −1.096 m/s. | Supports state-local prospective pursuit rather than a purely compositional explanation; not proof of sustained pursuit or cause of learning. Two PPO seeds command positive closing on average. |
| Action geometry | Sampled radial projection 67.0–77.9% SAC vs 26.3–29.7% PPO; spread falls in all six. SAC 2 reflection error 5.724 m/s. | Compression and asymmetry are established on these rows; neither alone explains failure. |
| Entropy | Endpoint sampled Box entropy 1.150–1.283 nats PPO vs −3.376 to −2.345 SAC, under native density conventions. | Eight independent draws per state measure within-state variation, not temporal coherence; not evidence of early-collapse causality. |
| Verification | All five contrasts reconciled, official hashes and caps passed; 34.94 s, 319.44 MiB, zero environment interactions or optimizer steps. | Coordinator source/output audit, not an independent local rerun. Uniform row weighting favors longer demonstrator encounters. |

**Recommended visual:** A compact diverging bar chart of the six deterministic pre-release closing means beside the final outcome comparison. This is stronger evidence of strategy specialization than interception counts alone. Use the official final results as the outcome evidence and B2 as a separate static diagnostic; do not label desired speed as observed speed.

### M4: Offline RL and the accepted B1 diagnostic

300 fixed demonstrations, 120 distinct starts; train 240 episodes / 96 starts / 9,245 rows, validation 60 / 24 / 2,188. Train rows are 7,990 pre-release and 1,255 flight. All six fits used the frozen data and 5,000 updates each, with no environment interaction during fitting.

| Method | IID prevention | Adaptive prevention | Interpretation |
|---|---:|---:|---|
| BC, three-seed mean | 58.33% | 12.07% | Competitive despite simple supervised objective |
| IQL, three-seed mean | 55.67% | 11.93% | Did not consistently improve upon BC |
| Expected demonstrator mixture | 62.68% | 22.24% | Select one demonstrator per encounter; not the mean submitted command |
| IQL − BC, paired seeds | −8.8 / +4.2 / −3.4 pp | −5.8 / +5.2 / +0.2 pp | Heterogeneous outcomes; conditional scenario uncertainty is not training-seed uncertainty |

| B1 observation | Seed 0 | Seed 1 | Seed 2 | Why it matters |
|---|---:|---:|---:|---|
| Whole-train ESS / N | 98.80% | 98.85% | 98.88% | Weight concentration is not gradient alignment. |
| Weighted vs unweighted gradient cosine | .8271 | .2333 | .7375 | Same IQL actor and same rows; only detached weights differ. |
| Gradient rotation | 34.2° | 76.5° | 42.5° | Material rotation at every endpoint under the prespecified descriptive rule. |
| Relative gradient difference | 62.46% | 98.22% | 72.15% | Mean-normalized results remain large. Does not establish historical Adam updates. |
| Greedy ranked above random on 46 conflicting matched starts | 42 | 37 | 43 | Weights differentiate observed actions; correctness of ranking under a common continuation policy is unknown. |
| Minimum target-Q outside [−1,1] during flight | 123/1,255 | 67/1,255 | 84/1,255 | Critic approximation error is concentrated during flight. |
| Terminal targets equal stored reward | 240/240 | 240/240 | 240/240 | Production Bellman masking agrees with independent reference on these data. |

Additional discussion: 274/275 minimum-target-Q bound violations occurred during flight (7.28% of flight endpoint-row predictions versus 0.00417% pre-release). IQL averaged 12.33 more IID interceptions but 39 fewer saves per 1,000 than BC. These support investigating phase-dependent learning errors, **not** a claim that critic error caused the final performance difference.

**Best mathematical takeaway for the presentation:** For fixed actor parameters and rows, let `z_i = −∇ log π(a_i|s_i)`. Then `g_w = E[wz] = E[w]E[z] + Cov(w,z)`. ESS measures the dispersion of weights, not their covariance with score vectors. A near-uniform weighting distribution can materially rotate the aggregate gradient. B1 directly demonstrates this at the frozen endpoints.

## 3. Environment, calibration and strategic interaction

| Issue | Evidence to present or have ready | Boundary / decision |
|---|---|---|
| Reference replication | IIT Kanpur penalty-shot keeper project: continuously steered puck and lateral keeper; reproduced mathematical fixtures, not original historical learning curves. | Attribute original implementation; distinguish enhanced 1v1 task and independent experiments. |
| Enhanced task | 25×24 m stylized field; 14 normalized observations, two desired-velocity actions, 0.05 s step, speed/acceleration limits, sparse terminal ±1. | Not a realistic penalty simulator. Explain pre-release contact versus flight save. |
| Pursuit geometry | Central example: attacker x=8 m at 4 m/s, keeper x=23.5 m initially stationary, 4.5 m/s cap, 8 m/s² acceleration, .7 m reach. Approximate contact time 1.89 s; release at depths 12/10/8 m takes 1.25/1.75/2.25 s. | Only the latest release permits contact in this idealized example. Actual discrete/lateral conditions differ. |
| Adaptive aim | Direct and adaptive have identical pre-release motion when physical latents and policy/noise are matched. Aim changes only at release. | Separate final banks do not identify the causal effect of aim; never attribute pre-release contact differences to the aim rule itself. |
| Calibration | StatsBomb: 128 matches, 3,172 shots, 165 flagged 1v1s, 90 eligible, 13 central. Metrica: small motion sample; zero verified ground-flight clips. | Shot-conditioned evidence informs plausible scales, not fitted encounter-start distributions or athlete maximums. |
| Sensitivity | Reach .5/.7/.9 m: greedy 67/81/88%, rush 69/75/85% on historical common development IDs. | Heuristic ranking depends on modeled reach. Do not imply universal rushing optimality. |
| Reactive feint | Design at `17306369`; final experiments reported complete by Mohzak, not yet independently authenticated. | Require actual results and authorization history. Cautious comparator is not presumed validated; activation and causal contrast must be reviewed. |

## 4. Mohzak — questions to resolve at the meeting

| Question | Evidence required | Why it matters |
|---|---|---|
| What exactly was executed? | Final branch, commit, protocol, changed files, approvals, actual IDs and encounter counts. | Design delivery is not experiment delivery; ensure baseline isolation. |
| Did bait induce keeper commitment? | Matched A1/A0 induction evidence, activation denominators, actual lateral velocity change and timing. | A direction reversal exploiting existing momentum is not automatically deception. |
| Did contingent reversal beat controls? | A4−A2 and A4−A3 paired goal-rate contrasts, uncertainty, ITT denominators, negative findings. | Separate the full reactive rule from timed reversal and unbaited evasion. |
| Was the cautious comparator meaningful? | Actual motion and effectiveness versus rush, comparable opportunities and verified implementation. | Do not present a weaker comparator as an empirically validated strategic alternative. |
| Did the experiment remain valid? | Disabled-interface equivalence, mechanical fixtures, trigger/release failures, stopping rules, no selection leakage. | Successful illustrative episodes do not prove an average strategic effect. |
| Can it enter the deck? | Accepted scientific handoff plus a concise interpretable figure and defensible conclusion. | If not accepted before deck freeze, mention only as proposed future work (or omit). |

## 5. Proposed ten-minute presentation structure

Speaking allocations are proposals for team confirmation, not assignments. Keep the main deck to roughly 7–8 content slides plus backup figures; do not attempt to present the entire investigation register.

| Time | Section / proposed owner | Essential content | Figure or evidence |
|---|---|---|---|
| 0:00–2:15 | Research question, reference, model and calibration — Mohzak (proposal) | Why 1v1 finishing; dynamics, state/action/reward; empirical scale and limitations. | One field schematic and small calibration funnel. |
| 2:15–4:45 | Online methods and results — Utsav (proposal) | PPO vs SAC, equal interaction budget, all-seed curves, rush/greedy baselines, seed variability. | Official learning curves and compact final prevention plot. |
| 4:45–6:45 | Strategy and generalization — Konark (proposal) | Pre-release vs flight, adaptive aim, B2 matched closing commands versus contact outcomes; feint results only if accepted. | One mechanism/outcome figure or analytical schematic. |
| 6:45–9:15 | Offline methods and B1 — Harley (proposal) | Mixed demonstrations, BC/IQL objective contrast, heterogeneous performance, ESS vs gradient rotation. | Paired seed results and compact gradient angle figure. |
| 9:15–10:00 | Conclusion — Utsav (proposal) | Strong heuristics, seed-sensitive strategy discovery, phase-dependent offline errors, limitations. | Three bounded conclusions, no speculative causal claims. |

If the team prefers a different division, retain a clear mathematical story and four-person participation. Put detailed M2 variants, entropy inversion, optimizer arithmetic, bound-violation tables, calibration sensitivity, reproducibility issue and unaccepted extension evidence in backup or Q&A.

## 6. Questions we should rehearse

| Likely question | Defensible answer anchor |
|---|---|
| Why didn't RL beat the heuristic? | Rush embeds model knowledge and acts proactively; learned recipes face sparse rewards, finite budgets and partial observation. We observed behavioral differences, not one isolated causal explanation. |
| Is SAC better than PPO? | Under our matched interaction budgets and selected recipes, SAC averaged higher IID prevention, with substantial seed variation. Optimizer work and architectures differ. |
| Did PPO fail to discover interception? | Official B3 did not, but historical variants did. Discovery and retention are different; supervised capacity and frozen GAE tests constrain simplistic explanations. |
| Why did SAC collapse? | The decline is established and temperature/last-batch entropy recovered from logs. Early checkpoints and replay samples are unavailable in inspected locations; the causal mechanism is unresolved. |
| Why didn't IQL consistently improve on BC? | It did not consistently improve across three seeds. B1 rules against negligible endpoint weighting effects; critic errors in flight and demonstration conflicts are observed, but no causal intervention isolates their performance impact. |
| Is adaptive testing out-of-distribution? | It changes opponent behavior relative to the training mixture and uses a separate held-out bank. Aim-only causality needs paired physical latents. |
| Are these results statistically significant? | Report paired scenario contrasts and conditional uncertainty on fixed endpoints, plus training-seed dispersion separately. Do not infer population-level superiority or equivalence from three seeds. |
| Can someone reproduce the experiments? | Frozen dataset, fits, ledgers and backups authenticated. Clean-checkout recollection has a known missing historical ZIP dependency; existing results remain intact. Repair is deferred, not silently patched. |
| Is rushing always optimal? | No. The fixed pre-release opponent rules and geometry favor some early interceptions; reach sensitivity changes heuristic ranking. Reactive behavior is a separate experimental question. |

## 7. Decisions and ownership to confirm before leaving the meeting

| Decision | Proposed owner | Current status / recommended action |
|---|---|---|
| Accept B1 evidence | Coordinator 03 | Accepted; record in the existing research register at next authorized update. |
| B2 endpoint diagnostic | Coordinator 03 | Accepted; record acceptance in the existing research register at next authorized update. |
| Final feint handoff | Mohzak | Reported complete; request remote publication and independent review. |
| Calibration attribution and figures | Mohzak | Confirm delivery and permitted usage. |
| Independent QA / defect review | Konark | Confirm status; do not infer completion from assignment. |
| Offline presentation material | Harley | Confirm ownership and delivery status. |
| Deck integration and evidence checks | Utsav + all | Choose shared deck, figure ownership, captions, fixed claims and slide transitions. |
| Research cutoff and timed rehearsal | All | Proposed Sunday, December 6; owner/team to approve. No new experiments on presentation day recommended. |
| Gates C/D, portability repair | Coordinator 03 + owner | C1 static registration recommended; diagnostic and assessment separately gated. Original C1 compares complete aim rules (continuous presampled direct aim vs five-target adaptive choice), not adaptivity alone. C2, D and repair deferred. |

## 8. Evidence links (pinned)

- [Frozen M0–M4 scientific baseline](https://github.com/assortedsphinx6/football-1v1-rl/tree/27527610ce9f31cf62d5ba95ccd2f526e74a1114)
- [Integrated main checkpoint](https://github.com/assortedsphinx6/football-1v1-rl/tree/1c82861d5062ea5e2f39d749b05f37de68e16413)
- [Gate A evidence audit, full hypothesis dispositions, literature and prospective protocols](https://github.com/assortedsphinx6/football-1v1-rl/blob/86b8d09d66433b784c3b7de793a7778e1032d868/results/m3_failure_modes/HANDOFF.md)
- [Gate B1 interpretation and checks](https://github.com/assortedsphinx6/football-1v1-rl/blob/a5a0eca886d70e7cf4ac2955f12b09e99036c721/results/m3_failure_modes/gate_b1/INTERPRETATION.md)
- [Gate B2 interpretation and checks](https://github.com/assortedsphinx6/football-1v1-rl/blob/534bd3cd9d6eb73c67466ae45a6e98f0444c0ded/results/m3_failure_modes/gate_b2/INTERPRETATION.md)
- [Latest candidate consolidated register (through B2)](https://github.com/assortedsphinx6/football-1v1-rl/blob/534bd3cd9d6eb73c67466ae45a6e98f0444c0ded/docs/handoffs/m3_failure_mode_investigation.md)
- [Mohzak's design-only handoff; not the completed experimental evidence](https://github.com/assortedsphinx6/football-1v1-rl/blob/17306369d0039df66e982dbf9d2bd30f32ba7c8f/results/reactive_feint_v1/REACTIVE_FEINT_HANDOFF.md)
- [Official online learning curves](https://github.com/assortedsphinx6/football-1v1-rl/blob/615b96c9e4b75461eeb52b90728ebf2f0b1f9fe7/results/m3_official/learning_curves.pdf)
- [Official M3 final prevention](https://github.com/assortedsphinx6/football-1v1-rl/blob/615b96c9e4b75461eeb52b90728ebf2f0b1f9fe7/results/m3_final/final_prevention.pdf)
- [Official M4 prevention](https://github.com/assortedsphinx6/football-1v1-rl/blob/27527610ce9f31cf62d5ba95ccd2f526e74a1114/results/m4_final/prevention.png)
- [Official M4 outcome counts](https://github.com/assortedsphinx6/football-1v1-rl/blob/27527610ce9f31cf62d5ba95ccd2f526e74a1114/results/m4_final/outcomes.png)

**Maintenance rule:** Revise this brief after Mohzak review and subsequent accepted gates only if the evidence changes what the team should discuss, present or decide. All scientific status changes and experimental approvals belong in the single consolidated research register.
