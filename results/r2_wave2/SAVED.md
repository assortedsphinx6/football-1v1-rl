# Saved-evidence closure for R2 Wave 2

## Duration and realized external return

The original sparse environment pays only on the terminal transition. A resolved encounter lasting T simulator transitions therefore contributes +γ^(T−1) for a prevention and −γ^(T−1) for a concession. An encounter that resolves on its first transition has exponent zero. The calculation uses transition count even for fractional final physics steps. It checks the outcome against the stored terminal reward, excludes unfinished training fragments and uses every completed assessment. Each IID entry below averages direct and dribbling equally. Each learned-policy family averages its three fixed seeds equally. [All per-policy, opponent and outcome groups](discounted_external.csv)

| Endpoint | Opponent | γ=.98 | .99 | .995 | 1 |
|---|---|---:|---:|---:|---:|
| M3 PPO | IID | −.1359 | −.2064 | −.2553 | −.3167 |
| M3 SAC | IID | +.0470 | +.0580 | +.0631 | +.0673 |
| Rush | IID | +.3409 | +.4807 | +.5715 | +.6800 |
| M3 PPO | Adaptive | −.4320 | −.6544 | −.8080 | −1.0000 |
| M3 SAC | Adaptive | −.3470 | −.5221 | −.6424 | −.7920 |
| Rush | Adaptive | −.0918 | −.1214 | −.1395 | −.1600 |
| M4 BC | IID | +.1076 | +.1361 | +.1514 | +.1667 |
| M4 IQL | IID | +.0846 | +.1012 | +.1083 | +.1133 |
| M4 BC | Adaptive | −.33905 | −.50499 | −.61826 | −.75867 |
| M4 IQL | Adaptive | −.33811 | −.50497 | −.61927 | −.76133 |
| R2a ordinary prefit SAC | Fresh IID | +.0568 | +.0547 | +.0475 | +.0333 |
| R2a freeze prefit SAC | Fresh IID | +.1729 | +.2361 | +.2752 | +.3200 |
| R2a ordinary prefit SAC | Adaptive | −.3398 | −.5123 | −.6313 | −.7800 |
| R2a freeze prefit SAC | Adaptive | −.2810 | −.4160 | −.5074 | −.6200 |

The M3 IID SAC–PPO contrast grows from +.1829 at .98 to +.3840 at 1. On R2a fresh IID the freeze–ordinary contrast grows from +.1161 to +.2867, equivalent at γ=1 to the observed +14.33 pp prevention difference. The registered R2a primary interception gain was +4.33 pp against a +5 pp criterion, so that screen failed. Average adaptive BC and IQL switch order between .99 and .995, with differences below .003 in magnitude throughout. These are revaluations of realized outcomes conditional on fixed policies. Retraining at another γ could change visitation and the policy.

There is a structural limit on claims about same-state ranking from these ledgers. For two individually realized terminal-only trajectories, opposite terminal signs have the same ordering at every positive γ. If signs agree, duration orders the returns identically for all 0<γ<1, with ties at γ=1. Thus a reversal across interior discounts requires averaging outcome-duration distributions. Same physical starts faced by two deployed policies can have different downstream states and actions. These ledgers cannot identify a single-action expected Q ranking at a matched intermediate state under a common continuation. The critic-ranking experiment has a separate estimand. SAC's entropy-augmented soft return also requires future log densities.

## R2a first contact, exposure and retention

The original 100,000-slot ring inserts transition j before that step's SAC update. The first eligible update for j is max(513,j) and the last is min(102400,j+99999), inclusive. The successor at j+100000 overwrites the slot before sampling. A completed interception episode ending at j with n transitions has n−1 precursor rows at j−n+1 through j−1. We checked episode continuity, joined the actual terminal tag by transition and physical ID, and checked all reported first/last samples against these bounds. [Per-event residence and native sample counts](precursor_residence.csv) · [Pinned original observer](https://github.com/assortedsphinx6/football-1v1-rl/blob/8b92ab7b4efd2e0abec0f353cd9fbce07a224f86/results/r2/native.py)

| Seed suffix | Arm | First contact / first sampled at | Total draws of that first terminal row | Training contacts / distinct sampled / total contact-row draws | Contact-episode precursor rows | Terminal-row eligible update opportunities |
|---|---|---|---:|---:|---:|---:|
| 1101 | Ordinary | 38,796 / 39,144 | 64 | 42 / 41 / 732 | 2,043 | 959,757 |
| 1101 | Freeze | 912 / 960 | 262 | 122 / 119 / 4,577 | 5,953 | 4,453,215 |
| 1102 | Ordinary | 40,266 / 41,153 | 65 | 160 / 152 / 3,135 | 7,200 | 3,963,650 |
| 1102 | Freeze | 768 / 780 | 317 | 93 / 86 / 2,894 | 4,802 | 2,617,683 |
| 1103 | Ordinary | 27,576 / 28,083 | 92 | 86 / 83 / 1,524 | 4,108 | 1,924,796 |
| 1103 | Freeze | 972 / 973 | 313 | 212 / 209 / 9,908 | 9,937 | 9,340,429 |

Seed prefixes are 196300. Across 715 training interceptions, actual terminal-row draws totaled 22,770. The 34,043 precursor rows had 1,116,389,497 eligible row-by-update opportunities, counting each resident row separately at each eligible update. Actual selection of precursor rows, their individual actions/states, and joint minibatch co-occurrence were not recorded. Seven terminal contact rows were overwritten within budget, all in freeze cells (1, 3 and 3). For example, the first 1101 freeze contact was drawn through step 99,872, remained eligible through 100,911, and was replaced at 100,912.

All three freeze actors discovered a training interception before thaw. By 10,240 steps the three first-contact terminal rows had already been sampled 137, 165 and 158 times (all contact rows 350, 406 and 483 draws). Critics and temperature received native updates during that interval; actor Adam was disabled. These totals measure repeated critic-side exposure while the actor held its supervised behavior constant. They cannot attribute an individual actor change after thaw to a particular sampled row.

| Seed suffix | Initial set size | Ordinary retained at 25,600 / 51,200 / 102,400 | Freeze retained at 25,600 / 51,200 / 102,400 | Post-thaw retention AUC, ordinary / freeze |
|---|---:|---|---|---|
| 1101 | 13 | 0 / 2 / 2 | 2 / 1 / 6 | 7.69% / 11.54% |
| 1102 | 20 | 0 / 7 / 13 | 0 / 0 / 8 | 17.50% / 0.00% |
| 1103 | 21 | 1 / 0 / 4 | 8 / 3 / 12 | 2.38% / 26.19% |

After 25,600 steps, the ordinary actors intercepted one of 54 initial seed-by-start assignments and freeze intercepted ten. At the endpoint those counts were 19 and 26. The earlier 10,240 freeze retention of 54/54 follows directly from unchanged deterministic actor weights and common scenarios. Seed 1102's freeze arm started discovering and sampling contact terminals much earlier but had fewer total contact draws and recovered fewer initial diagnostic contacts at the endpoint than its paired ordinary arm. A terminal contact generates extra replay exposure only after it has been discovered. Its observed association with retention does not identify a causal replay-dose effect. The original invocation remains stopped during receipt serialization with completed cell evidence reconciled independently. [Full R2a outcomes](https://github.com/assortedsphinx6/football-1v1-rl/blob/8b92ab7b4efd2e0abec0f353cd9fbce07a224f86/results/r2/empirical/NUMERICAL_RESULTS.md)

**Identical-replay critic reset is infeasible retrospectively on R2a.** Authenticated actor snapshots, learner digests, counters, critic/target/temperature identity witnesses, terminal exposures and episode outcomes cannot reconstruct native online and target critic weights, Adam states, replay observations/actions/next states, terminal flags, buffer cursor content, or the complete subsequent ordered minibatches and policy-noise realizations. Terminal exposures do not identify precursor samples. The original M3 endpoint archive can supply a frozen critic for scoring, while its final parameters and Adam moments do not reconstruct a historical replay control. A prospective discriminator would need one newly authorized full learner-plus-replay serialization, verified state-equivalent branches, an explicit choice of critic/target/optimizer reset, and exactly coupled minibatch indices, data and noise on a fixed-replay suffix. Ordinary online collection after divergent actors would change data and the estimand. No retrospective identical-replay intervention is supported.

## PPO optimization and exploration disposition

The official PPO histories recorded unsigned ratio-threshold crossings of 6.16%, 6.71% and 6.48% averaged over the ten logged rollouts per seed. The active surrogate mask additionally needs a positive normalized advantage above the upper ratio threshold or a negative one below the lower threshold. Its per-minibatch signed omitted score vector needs the contemporaneous per-row score gradients. None of the logged official repeated epochs preserves that joined history. The independent frozen A2 archive *does* retain signed score-gradient evidence for a different question. At λ=.95, possession actions contributed .791 and .939 of the full gradient's signed projection, with pre-release gradients showing .925 and .941 cosine alignment to realized-return gradient estimates. The two frozen pre-release critic EVs were .00356 and .09089, and alignment was nonmonotone across .95/.98/1. The saved terminal Adam moments support a final mathematical step calculation, without a reconstruction of earlier optimizer states or phase-specific suppression. Hold D2 (.05→.10) and a λ sweep. [Authenticated R2b readback](https://github.com/assortedsphinx6/football-1v1-rl/blob/3f14f0fcee445c23fd52ce3248be786b5742986c/results/r2/r2b/HANDOFF.md)

**Close unchanged E1.** C3 missed its −0.50 m gap threshold and +0.02 wall safeguard, and neither arm used ten constructive interception opportunities. For the distinct conditional E2 design, store pre-tanh actions and predecessor observations/preimages with episode boundaries. Under each candidate θ, recompute the previous residual e=(u_prev−μ_prev)/σ_prev. In possession of that history, the current latent law is diagonal Gaussian with mean μ+ρσe and scale σ√(1−ρ²); at reset use mean μ and scale σ. Compute transformed log probability by subtracting the sum of stable tanh log-Jacobians from the conditional Gaussian log density. Evaluate old/new at the same fixed history, allowing gradients through the candidate predecessor parameters. The Jacobian cancels for policy ratios and conditional KL. Conditional entropy still contains its expectation. Shuffled minibatches must carry predecessor context across rollout cuts, with a reset only on episode change; bootstrap time-limit values separately. Use the same history-aware critic and rollout interface in the ρ=0 control. On synthetic paths the archived joint-density discrepancy at ρ=.9 was 1.14×10⁻¹³ and the conditional KL discrepancy below 3.3×10⁻¹⁶. This closes the analytic question for the AR-tanh candidate. Native PPO-buffer integration and a physical discriminator for E2 training remain outstanding; no E2 training is released. [Math fixture](https://github.com/assortedsphinx6/football-1v1-rl/blob/3f14f0fcee445c23fd52ce3248be786b5742986c/results/r2/r2b/fixture.json)

Reproduce the saved return and residence files with the pinned NumPy environment from the worktree root via `../football-1v1-rl/.venv/bin/python -IB results/r2_wave2/saved.py`. Inputs are the frozen M3/M4 final ledgers and the archived R2a native cells at the pinned Git commit; the script recomputes hashes and writes two sorted-by-source readbacks. No simulator, checkpoint fitting or bank reset is used.
