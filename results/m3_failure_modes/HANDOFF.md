# The Art of the Finish · Gate A evidence handoff

**December 4, 2026 · FINM 33165 · Independent review for Master Coordinator 03**
Scientific base `1c82861d5062ea5e2f39d749b05f37de68e16413` · Candidate branch `research-m3-failure-modes-v1`. The owner authorized evidence review and publication. Coordinator 02 approved the transition to Coordinator 03. The [consolidated register](../../docs/handoffs/m3_failure_mode_investigation.md) carries the decisions and backlog. This report supplies the evidence for its December 4 Gate A update.

## A. Executive findings

Rush prevented 840 of 1,000 IID goals and 210 of 500 against the adaptive attacker. It exceeded every learned endpoint. The paired data show several ways to obtain prevention. SAC seed 1 intercepted in training and evaluation. SAC seed 2 recorded **zero training interceptions** yet intercepted 21 times on IID and 12 times on adaptive. Historical PPO variants intercepted with both clipped and transformed actions. What needs explaining is the frequency, retention and value of strategies under the selected recipes.

All three official SAC policies lost deterministic prevention at their first scheduled development reading. At that reading, a reconstruction from the actual temperature losses gives **positive** sampled squashed-action entropy for all three seeds while α was already about 0.0027. The saved records distinguish loss of prevention from a claim of uniformly collapsed policy entropy. The observations resolve neither the ordering of events inside the first 20,480 steps nor the causal effect of temperature.

The offline data offer a direct test of one proposed mechanism. At 46 of 48 common training resets, random and greedy submitted commands more than 0.5 apart in Euclidean norm on the identical observation. Greedy and rush never differed by that much at those resets. Meanwhile IQL had weaker weighting differentiation in aggregate than in some shot-flight groups. These facts narrow the hypotheses about imitation conflicts and credit assignment. The closed-loop effect of either remains unknown.

**One confirmed clean-checkout collection defect.** The M4 inventory reader opens an untracked local ZIP before using the frozen exclusion snapshot. All 25 scientific payloads used from that ZIP match the committed expanded files and the collection receipt. The failure concerns prospective reproduction from a clean tree. The existing dataset, six fits and outcomes remain authenticated. No material defect explaining the measured performance emerged from the reviewed paths. Section E gives the precise scope.

**Recommendation: CONDITIONAL GO** for one bounded, train-row, endpoint-only Gate B after independent review and explicit owner approval. Highest priority is measuring how much IQL weighting changes the actor gradient on fixed observations, where the checkpoints and denominators are recoverable. Static endpoints cannot identify the early SAC trajectory. The presentation can proceed on the accepted evidence without any later gate.

## B. Source and artifact inventory

### Chain of custody

| Anchor | Checked relationship and purpose |
|---|---|
| `615b96c9e4b75461eeb52b90728ebf2f0b1f9fe7` | Frozen M3 ancestor of the scientific M4 endpoint. Keep its original environment as the control. |
| `27527610ce9f31cf62d5ba95ccd2f526e74a1114` | M0–M4 scientific tree `3ec68f974665be768d20587c543038d6204f12b1`, 233 tracked files. |
| `1c82861d5062ea5e2f39d749b05f37de68e16413` | Remote main and direct child of the preceding commit. Full Git diff shows only AGENTS.md, PROJECT_SCOPE.md, README.md and TODO.md. All scientific blobs and modes agree. |
| `99bf46d87b6146e164f84b695f88890fbfa66346` | Remote docs-dec4-handoff-refresh. Newer than the initial attachment's `afcdc52669d4a47c05f938c8c381318adcbd15db`. Original register 80,221 bytes, SHA-256 `a73697baad7b1005eb4f4e11442fd9d589f8b65ec829d83fc1d9d2875613e17b`. Coordinator 01/02 originals 89,557/48,060 bytes, hashes `bf55093e0cde0ceaad39ead839c79fa175b224e68b76e319b5a803a8494a98b1` / `88c04025ba597a614a3cc55596b96e7694b1ceaadec7b738230d71024c6efc01`. |
| `17306369d0039df66e982dbf9d2bd30f32ba7c8f` | Remote research-mohzak-reactive-feint-v1, parent exactly frozen M3. Only added file is the 167-line design handoff, SHA-256 `d8306520d8c08a7defd7d04eba46da9a2a39a5cd06176708ecf5b9ff8c41bb82`. |
| `18b870855580e843baacbf3b0bcae3225a37ed9e` / `c70199b72f7ac15f4c0ec2b45b736d41036eb08e` | Historical PPO diagnostic checkout as identified in the archive / pinned original IIT Kanpur checkout verified locally. |

The primary checkout was on integrated main. Its M3 sibling is a separate repository checkout at `24d091c351859e7309b30624e0f3a243a1e277d2`. Local branches, linked worktrees and remote heads showed no pre-existing research branch. The candidate worktree is the sibling `football-1v1-rl-failure-modes` under the owner's `Desktop/1V1 Football`. Source notes include the full three dated handoffs at the documentation anchor, the integrated scope, governance, README, TODO, research notes, replication audit, archive/preflight, QA, calibration, presentation and feint briefs, notebook cells and committed verification records. Earlier pending-M4 statements describe their original dates. [Retirement 01](https://github.com/assortedsphinx6/football-1v1-rl/blob/99bf46d87b6146e164f84b695f88890fbfa66346/docs/handoffs/master_coordinator_01_retirement.md) · [Retirement 02](https://github.com/assortedsphinx6/football-1v1-rl/blob/99bf46d87b6146e164f84b695f88890fbfa66346/docs/handoffs/master_coordinator_02_retirement.md)

### Availability at this review

1. **Authenticated and accessible.** All six M3 endpoint ZIPs in the primary checkout under `artifacts/m3-official-v1/official-01/{algo}-s{seed}/m3-official-v1-{algo}-official-s{seed}.zip`. Each matches its run manifest. The six original CSVs equal the decompressed committed ledgers by SHA-256. Source hashes in M3 provenance and the six run digests in set.json match. Official optimizer state members are listed below. The historical preflight seed 907 had prevention 34/35/31% PPO and 22/37/32% SAC at 0/2,048/4,096, zero training interceptions, and 90 completed training encounters per method. These preflight endpoints have separate identities. Endpoint optimizer moments summarize a history but cannot reconstruct its individual gradients.
2. **Authenticated and accessible.** M4 `results/m4_dataset/{transitions.npz,manifest.json,partition.json,plan.json,inventory.json}` and files receipt, all six `results/m4_fits/{method}-s{seed}/checkpoint.pt` and diagnostics, plus original local fit copies under `artifacts/m4-mixed-paired-v1/official-fits-01`. The NPZ is 634,162 bytes, SHA-256 `9cc8b63ce4f3c3d18c28657a900903686f75482de556b328b7c732816217eae2`. Checked packet bytes, ZIP CRC, tensor archive member names and serialized optimizer key names using pickle opcode inspection, without executing pickle or loading models. Dataset before/after, init and sampled-row hash receipts agree within method pairs. Both final raw ledger hashes match their evaluation manifests. The accepted notebooks 00–05 and archived M2 notebook parse and contain no saved error outputs.
3. **Authenticated and accessible.** Historical M2 readiness, repeats, reward, action and optimization manifests and ledgers; preflight and M1 records; M2 deterministic/stochastic profiles with selected trajectory frames and plots; calibration notebook 05 and manifest. M2 trained binaries and M3 preflight seed 907 are genuine separate experiments. They cannot stand in for an intermediate official policy. Appendix inventories give file-level paths, sizes and hashes. Historical trajectories illustrate their own configuration, seed and scenario.
4. **Present inside archives.** The three backup packages below are directly readable. Verified CRCs, SHA256SUMS and every alias in paths.json where present, then hashed the retained restored paths at the receipt destinations. The supplement contains 37 scientific/project files, RESTORE.md and SHA256SUMS; 38 checksummed paths includes RESTORE.md. No extraction was necessary.
5. **Reported or uncertain.** Prior authors report original runtime validation, reloads, equality tests, calibration rerun and training clocks. This audit checked their records and bytes; independent execution of those historical procedures is outside Gate A. The official training log is empty. The original raw M3/M4 final CSVs in the primary checkout’s respective final-01 directories match the published decompressed bytes, and both original evaluation manifests match. All seven files in the original dataset-01 directory match their published counterparts. No independent elapsed-time trace follows from its existence. Four historical shared-chat URLs (PPO static, calibration, strategic interaction and online failures) were unavailable through the research browser. Use the dated records and recovered numerical archive for attributable claims. The independent deception addendum is described in the register; a standalone primary copy was not independently authenticated.
6. **Not found in inspected locations.** No intermediate *official* policy, early optimizer snapshot, replay dump or per-update minibatch sequence appeared in the two original artifact trees, the three backup inventories and their aliases, or the A34 archive. **Not historically recorded by the inspected runner:** `training.py:174–225` stores scalar summaries on the grid and calls model.save only at the budget. SB3 common/base_class.py:303–322 explicitly excludes replay/rollout buffers from ordinary model saves. The official writer records episode summaries, not full trajectories or per-transition gradient histories. Whether anyone made a separate private capture remains uncertain. Lack of raw calibration downloads inside these packages accords with their stated exclusions. The expected data/calibration directories were absent from both original checkouts. Source revisions are StatsBomb 4b73468fc5b0f1950f9f66fada70ad3a4f9327cb and Metrica e706dd506b360d69d9d123d5b8026e7294b13996.

| Workspace path | Bytes | SHA-256 | Members | Mapped paths | Matching retained restore |
|---|---|---|---|---|---|
| backups/20261204T062157Z/football-evidence.zip | 50342726 | 001fe10965eee58025686246abc22b6098663814104899952a9ac07691e570c5 | 376 | 582 | 582 |
| backups/20261204T190605Z/m4-supplement.zip | 844523 | e9596623964a332f65dfdfd167562f5314032cab08e4644db636f3dea2024bb0 | 39 | 38 | 38 |
| backups/20261204T232747Z/m4-completion.zip | 2886920 | a89de94e9f026fcbfcffc4705b10ec20c5c7a929948c1ce86afade5667deb348 | 70 | 97 | 97 |

| M3 endpoint | Bytes | SHA-256 | Optimizer members |
|---|---|---|---|
| ppo-s0 | 476156 | b72d03fdcf6066eca4c7b2fd97f1282bb3b760177593c21574f2ad2fa91c2156 | policy.optimizer.pth |
| ppo-s1 | 476160 | a795d4384e094c215736795e687d357a6d929ebf1ea8ef44be3ec14e28dc5384 | policy.optimizer.pth |
| ppo-s2 | 476156 | b23b867b94f6eeb78f2d8e3561e7bf1f348c53e98466eb893c7d43f5481a2404 | policy.optimizer.pth |
| sac-s0 | 120584 | c263552e6868cab2f4bda3da2ad698154898d999631e95436c6d19b00dd7cf9c | actor.optimizer.pth, critic.optimizer.pth, ent_coef_optimizer.pth |
| sac-s1 | 120584 | 87c63f4cd3e84ec9bb08a26e164458e2b32079d001f691e645bbdf3da09911f7 | actor.optimizer.pth, critic.optimizer.pth, ent_coef_optimizer.pth |
| sac-s2 | 120580 | 5b9d611a73c5f60d5f1b21fb2db0793c6719cca6cf707e007787ceb0d0c1c635 | actor.optimizer.pth, critic.optimizer.pth, ent_coef_optimizer.pth |

| M4 endpoint | Bytes | SHA-256 | Optimizer groups |
|---|---|---|---|
| bc-s0 | 28047 | 4d74d85b15f886f6e480cda068697109adf0a47e32753be16b57a7c3a0fa9fd5 | actor |
| bc-s1 | 28047 | c1d492c6ad6d9512c9eb3fc2922d909fd2d8107e977ce8f3ac48fe3e0f061e4e | actor |
| bc-s2 | 28047 | 464050303a9789231554492e1e25506fd199bbe049f3d5d69b65956816903882 | actor |
| iql-s0 | 284639 | 0a87ce62d523b7c83599e2a8958d793ea8d19f9371aaa36a8048a097f5b0603c | actor, joint_critics, value |
| iql-s1 | 284639 | 6f562ff5668feeb57f44d9091307e623fdad44cb3441182cda6693dce1d975aa | actor, joint_critics, value |
| iql-s2 | 284639 | c80f6e68cdc6e61fb21d2114ff77aa2067bff5e2d518e172c71ae2ff1a01c01a | actor, joint_critics, value |

### A34 recovery and surviving copies

The standalone `independent-ppo-diagnostics-18b8708.zip` sits directly in the project root. It is **30,639,778 bytes**, SHA-256 **`b4159845116bf293f5de801296a717a96ca08bd95f4fc5c401cbeab357b8dd95`**. The comprehensive ZIP contains a byte-identical member under that exact name; `paths.json` maps it directly, and the retained `base/independent-ppo-diagnostics-18b8708.zip` matches. The original loose `/private/tmp/football-ppo-diagnostic.5qG1zyqs/artifacts/` also matches all 37 payloads and the TSV. There are 38 members: 37 independently size/hash-checked entries plus the inventory, which includes its own line marked `self`. The other two supplements serve different purposes. No recovery by reconstruction. From the actual arrays, the 240 capacity-probe starts and both sets of 512 frozen-policy starts all belong to the M4 exclusion set. None overlaps the 120 M4 starts. Recomputing 1−Var(G−V)/Var(G) on the archived pre-release rows gives .0035593 (17,839 rows) and .0908925 (17,735 rows), directly confirming the prior value-fit finding.

| Actions | Recovered evidence and consequence |
|---|---|
| A05 / A34 | inventory.tsv, commands, historical handoff, verification receipts, scripts, figures and logs. The first checkpoint check failed when it counted a partial trailing episode among completed outcomes. Corrected historical verification keeps the open tail for interaction accounting. Both attempts survive. |
| A07 / A08 | checkpoint verification, supervised fits and archived frozen experience for two A2 policies. Use prior deterministic/stochastic and capacity measurements. SB3 online policy binaries live elsewhere. |
| A10 | Lateral reflection, response to perturbation and pre/post-squash saturation calculations already exist. The mirrored historical diagnostic and counterfactual labels have a different sampling population from M4. |
| A22 | Two frozen GAE analyses, protocols, row arrays and ratio-one gradients already cover three λ settings. They justify deprioritizing a repeat. The archived gradient was computed historically. |

The reproducibility appendix gives the exact member digests. Publication includes metadata and derived aggregate evidence only.

## C. Historical reconciliation

**M0 and M1.** The original puck steered throughout its flight, the bar moved laterally and the terminal check tested goal before contact. The enhanced environment added independent release and a second keeper action. Replicated mathematical fixtures include a centered save at step 88 and an unopposed goal at 90. No authenticated historical SAC score was published by the IITK authors. A frequently repeated 64-scenario M1 result of 36 saves and 12 interceptions belongs to greedy. The historical PPO replay on those starts was reported as 10 saves and no interceptions. A different 128-scenario evaluation recorded 34 PPO saves. Separate denominators matter. [Replication audit](../../docs/REPLICATION_AUDIT.md)

**Every historical online recipe.** Appendix 1 joins each historical run manifest to its ledger, including both 4,096-step smokes, 20,480-step pilots/repeats, extended sparse, shaping, distance, A0/A1/A2 and B1–B4 runs. For each training row, cumulative episode steps equal its `transitions` value, including an open final episode where present. The first interception is the cumulative count **including** the terminal step (one-based count across the run). `training.py:74–90` records the callback counter. `action_sandbox.py:113–124` takes the first matching training row, reused by `optimization_sandbox.py:157–162`. A zero-based array offset would be one smaller. All tables retain the recorded counts.

| PPO configuration | Seed | Training I | First completed transition | Endpoint dev saves / I, per 100 |
|---|---:|---:|---:|---:|
| A1 sparse | 23 | 14 | 23,741 | 26 / 9 |
| A2 sparse | 23 | 53 | 19,913 | 10 / 4 |
| B1 | 23 | 44 | 25,113 | 38 / 11 |
| B2 | 17 | 5 | 93,263 | 22 / 2 |
| B2 | 23 | 15 | 25,097 | 27 / 1 |
| B4 | 23 | 7 | 85,794 | 22 / 4 |

B3 was selected by the registered mean endpoint criterion with worst seed, normalized trapezoidal area, stability and simplicity supporting interpretation. B1 and B3 tied at 42% mean. B3 had worst seed 39% and AUC 37.48%, versus 35% and 35.40% for B1. B3 bundled rollout length, width, epochs, batch, clip and entropy settings. B1 isolated long rollouts against A2; B2 changed its entropy coefficient; B4 used long rollouts with the A1 action. None of the B3 seeds intercepted. The selected recipe favored consistency on a repeatedly used development bank. Among historical B2 seeds, mean deterministic pre-release approach was 2.84/2.60 m/s and median longest approach 1.45 s for both. For B3 it was 0.86/0.67 m/s and zero median sustained duration. Those saved motion summaries support a behavioral comparison. A terminal contact alone carries no such information.

**Independent PPO diagnostics.** A0 pre-release sample clipping reached 99.6/99.97%, A1 sparse 53.6/64.1%. Under A2 there was zero Box clipping, but 1.4/93.9% of samples had a component of magnitude at least .99. Physical radial projection affected 29.5/95.8%. Seed 23 repeatedly advanced but its extreme command had little forward sensitivity. A2 seed 17 seldom advanced despite substantial variation. On reflected observations A2 pre/flight effective residuals were .376/.357 and .487/.891. Greedy was exactly equivariant on the saved probe. This supports asymmetry without establishing its outcome cost.

The 32×32 supervised actors had validation action MSE .00523/.00510 and reached 75/78% dev prevention. Their 128×128 counterparts reached 73/71% despite lower MSE. They had counterfactual greedy labels, distinct from sparse online feedback or the mixed M4 dataset. On 512 historical stochastic starts per A2 checkpoint (22,894/22,297 transitions), pre-release value explained variance versus realized return was .00356/.09089. With rollout boundaries and minibatch normalization, subset gradient cosines at λ=.95/.98/1 were .793/.514/.313 and .378/.419/.243. Full-episode λ=1 agreed with MC return minus V within 7.1×10⁻⁷. These are ratio-one gradients on frozen trajectories. They measure neither the later clipped epochs nor the true conditional advantage. The evidence weakens capacity impossibility and a blanket recommendation to raise λ; no higher-λ training comparison was performed.

**Sparse reward and historical SAC.** Extended sparse SAC seeds 17 and 23 first intercepted at 34,835 and 33,658, then recorded 135/153 training interceptions and ended at 70/74% development prevention. Short SAC endpoints were 1/31/18% at 20,480 for seeds 17/23/41. Seed 23 later reached 1% at 28,672. Prefixes in repeated runs using the same seed/stream are not independent replications. At seed 23 the potential wrapper moved PPO from 4% to 21% and SAC from 74% to 48%; SAC recorded no interception in the shaped run. The adapted terminal-distance reward made 548 of 549 conceded endpoint goals positive across the eight distance-trained policies. Each visited the goal-side wall in every endpoint encounter. In the enhanced task the keeper can reduce longitudinal distance while conceding. At distance `d < √(log(2)/3)`, `2 exp(−3d²)−1` rewards the concession. This was a demonstrated objective misalignment in a rejected historical experiment. The official runners used sparse reward. [Historical profiles](../m2_action_sandbox) · [Optimization plan](../../configs/m2_optimization_sandbox.json)

## D. Disposition of hypotheses and actions

The full historical definitions, subhypotheses and low-priority candidates remain in §§5 and 9–13 of the [register](../../docs/handoffs/m3_failure_mode_investigation.md). Each row below identifies the evidence against the strong version of the claim and an observation that would change the assessment. P0 concerns validity or presentation, P1 a near-term discriminator, P2 a conditional follow-up and P3 a deferred extension. B/C/D denote the separately costed protocols in §§I–J. Section F identifies the relevant studies by author.

| ID and precise claim | Evidence and competing explanation | Smallest discriminator, prediction and falsifier | Disposition, priority, sources |
|---|---|---|---|
| H1 · Early entropy emphasis relative to sparse reward displaced a useful incidental deterministic SAC policy. | All three troughs coincide with large α adjustment. The saved loss implies positive sampled entropy at the trough; a deterministic mean can become harmful while stochastic actions remain varied. Initialization near a stationary keeper, ordinary specialization, shifting visitation or Q error also fit. No within-interval performance or early weights. | Endpoint B can locate saturation today only. To distinguish causal early temperature effects, conditional D1 changes initial α alone. Prediction: milder loss of early paired AUC with altered entropy/Q balance. Reject a consistently beneficial intervention if the paired pattern fails the preregistered rule. | Trough and temperature adjustment established; attribution unresolved. P1, high cost for a causal test. SAC 2.7.1 `sac.py:169–190,227–295`, `training.py:174–215`. Haarnoja, Björck. |
| H2 · Independent commands do not sustain an approach long enough under bounded acceleration. | M3 PPO zero contacts, B3 low forward persistence. A2-23, B1-23 and both B2 endpoints contain approach motion and contact. Coherent but saturated approaches can still concede. SAC-2 transfers contact without ever labeling a training contact. | C fixed policies on matched starts measure duration, closing rate, minimum gap and contact. If sustained approach is comparable at matching opportunity yet contact differs, simple lack of persistence is inadequate. A single D factor is justified only after identifying whether direction or credit is limiting. | Supported in historical policies, unresolved for official trajectories. P1. `env.py:61–88`, `behavior_diagnostics.py`, `evaluation.py:81–129`. Raffin, Matheron. |
| H3 · Noisy pre-release values and normalized, clipped advantages suppress useful PPO updates. | Frozen A2 pre-shot EV near zero, but λ changes mixed gradient stability, B3 learns more saves, and all official Adam counts meet schedule. Small logged KL indicates small measured distribution change over the last epoch; it does not measure alignment with pursuit. Delayed feedback, policy support and shared norm clipping compete. | Use existing A2 gradients first. A future explicitly instrumented single-factor PPO study must compare per-phase advantage, pre/post-clip actor contribution and realized parameter steps at matched batches. If contact advantages are consistently informative and updates retain the behavior, the proposed credit bottleneck weakens. | Weak value predictions established for A2; a universal λ remedy weakened. P2, Gate D only for actual update histories. `ppo_actions.py:64–97`, SB3 `ppo.py:205–280`, `buffers.py:403–439`. Schulman GAE/PPO, Engstrom. |
| H4 · Early replay biases SAC towards poor actions, or rare successful transitions persist long enough to redirect learning. | Warm-up 512, circular 100,000 buffer, UTD 1. Seed 1 success precedes growth, but seed 2 eventually intercepts in evaluation. Same-sized buffers cannot explain differences without differences in contents, sampling or optimization. | With future authorized trace, retain insertion/update IDs, age and outcome. Compare actual phase/outcome sample shares to uniform residence-time expectations. First contact at 33,957 leaves a full FIFO by about 133,957; persistent later performance alone cannot imply literal retention of that row. Equal visitation and no oversampling reject a sampling imbalance, not representation primacy. | Unresolved, historical minibatches unavailable. P2, expensive prospective trace before any replay intervention. `training.py:165–183`, SB3 `off_policy_algorithm.py:449–506` and `buffers.py:247–325`. Nikishin. |
| H5 · The policy loses control authority through squashing/projection or cannot distinguish latent intent with 14 inputs. | Boundary mass, radial projection and learned reflection errors are observed in A2. Small supervised actors and greedy achieve good performance with these inputs. Several state latents are hidden, but interpolation or incomplete coverage can also give low sensitivity. | B compare submitted/projection, matched mirror residual and response to identical observed states. Small projection/saturation under all failed endpoints weakens actuator-only explanation. A state-history or privileged-latent upper bound requires a different controlled study; history cannot reveal an independently drawn unreleased target. | Many-to-one map and incomplete observability established; relative learning cost unknown. P1 B, A10; representation changes P2. `env.py:14–33,61–88,116–148`, `ppo_actions.py:23–52`. Raffin, Mania. |
| H6 · Discounting or incompatible reward ranking explains the tendency to retreat. | Terminal magnitude discounts as γ^(T−1). Historical distance reward favored close conceded goals; valid potential shaping had mixed effects. Official sparse reward does not award close concessions. Conditional on a particular direct/dribbling scenario and conceding, the unimpeded shot path fixes goal timing. | Saved IID lengths/returns in Appendix 2. Compare matched rankings and identical-scenario concession times; different times from *solely* retreat on a fixed unaltered goal path would contradict the source model. Gate D reward changes need a new isolated question. | Historical reward hacking established; official discount-causal hypothesis unresolved. P1 arithmetic complete, further interventions P2. `env.py:51–58,221–255`, `shaping.py:30–37`, `terminal_reward.py:9–32`. Ng. |
| H7 · Fixed pre-release motion favors contact, and adaptive release aim attacks weaknesses of late positioning. | Rush/greedy lead both banks, shot-conditioned saves deteriorate. But independent IID contains dribbling and different starts. Five-aim choice happens only after possession motion. | C use same physical latents and actions up to release, change aim only. Any difference in pre-release contacts falsifies isolation. Aim effect predicts a post-release paired difference among identical pre-release survivors; a zero or reversed contrast weakens that mechanism for those policies. | Structural timing established, causal cross-bank magnitude unresolved. P1, C only. `opponents.py:19–66`, `env.py:184–204,220–251`. Cobbe, Shafizadeh. |
| H8 · Matched interactions mask differences in optimizer work, seed variation and scenario exposure. | PPO/SAC step ratio 25.536, row-use ratio 6.384. PPO rollouts and SAC replay sample different experience. Three-seed dispersion and leave-one-out results vary. Stronger architecture, more optimizer work, exploration and shorter episodes change jointly. | Arithmetic and matched contrasts now; future crossed init × stream or equal-wall-time design answers different estimands. If variation transfers with stream across initializations it weakens an initialization-only account, and conversely. No finite three-seed CI proves equivalence. | Unequal compute and seed confounding established. P0 communicate; P2 crossed design deferred pending budget. `training.py:112–125,159–184`, `official.py:286–316`. Agarwal, Andrychowicz. |
| H9 · Real-world sampling and assumed physics limit external validity and can change the heuristic ordering. | 90 shot-conditioned observations, 13 central, no aligned encounter starts, zero verified ground-flight clips. Existing reach perturbation changes rankings, while the four keepers' dt results change less. Neither determines athletes' causal reach. | Use the existing sensitivity rows. To test transportability, an independent possession-onset sample would include pre-shot losses and measured field geometry. Stable rankings across plausible reach values would weaken sensitivity for that pair; already contradicted for greedy/rush here. | Established modeling and selection limitations. P0 explain. New collection/recalibration deferred, A14 P2. `config.py`, `env.py:14–33,221–251`, notebook 05. Shafizadeh, Huang. |
| H10 · Advancing can beat mandatory release geometrically but a side-step or timing response might exploit commitment. | Continuous central bound below; rush is strong empirically. Some releases precede reachable contact, and angle/pressing trade-off changes with speeds. Feint design has no empirical outcomes. | Paired aim-only C isolates release difficulty. Mohzak's separate design compares reactive A4 with timed A2 and unbaited A3, matched induction and trigger participation. No induction/activation or no excess goals would weaken the specific deception story; geometry alone may explain an A4 result. | Conditional reachability established, game-theoretic optimality and deception unresolved. P1 theory; separate A15 review; A16 blocked. `evaluation.py:32–124`, `opponents.py:49–66`. Shafizadeh, Haarnoja soccer. |
| H11 · Additional mechanics could change which goalkeeper is effective. | Shared contact disk and deterministic possession omit tackle/save distinctions, reaction, costs and strategic release. Reach sensitivity demonstrates dependence on one modeled parameter. No accepted counterfactual for the other mechanics. | Each requires a single versioned change, fixed heuristic control, matched fresh starts and a mechanism observable before adding RL. E.g., if separating tackle reach reduces no eligible contacts at matched geometry, that proposed channel is weakened. Budget zero pending an independent scientific question. | Established omissions; effects deferred P3, A17/A26. `config.py`, `env.py:206–280`, `geometry.py:11–73`. Huang, Kurach. |
| H12 · Replication, event order, targets or evaluation implementation could account for the apparent learner failures. | Static contracts and saved invariants agree across official runs. Original fixtures and score provenance differ from enhanced task. A genuine untracked packaging dependency affects clean collection. A logged metric alone cannot test every history-dependent path. | Source-to-receipt audit in §E. A mismatched hash, terminal mask, unit, ID or denominator would invalidate its affected scope. All 25 omitted-package payloads match. A source-only reproduction test for the inventory reader would require its external ZIP or later approved repair. | Confirmed collection portability issue; material performance bug unestablished. P0 audit now, A18 independent. `reference.py:25–76`, `offline_collect.py:100–150`. IITK, Engstrom. |
| H13 · Diagnostics and evaluation confound specialization, temporal credit, episode exposure and intent. | M3 terminal ledgers include outcomes and steps, omit the action path. Dev starts reused for selection, final endpoints fixed. Seed 1 gets more resets; actor/critic loss, action SD and return conditional on future success have distinct meanings. | Read actual optimizer counts, phase/seed/prevention and conditional saves. Match future trajectory landmarks by pre-action state, show missing/early terminals and survivor denominators. Equivalent approach histories in unsuccessful policies would weaken a pursuit-only reading. | Measurement limitations established; state-local cause unresolved. P0 estimands, P1 B/C if approved. `evaluation.py:140–179`, `official.py:193–244`, `m3_final/verify.py:116–142`. Agarwal, Björck. |
| H14 · Mixed actions, weak IQL advantage ranking, critic approximation and covariate shift limit offline performance. | Paired seeds, high ESS, local phase differences, out-of-range estimates and directly observed conflicting reset labels. Seed 1 IQL beats paired BC, every endpoint intercepts, and better imitation RMSE need not yield better closed-loop actions. | B fix the IQL actor and rows, change only weights in actor gradient; measure relative norm and angle by phase. Bound-violation locations/terminal target checks and identical-state rankings separate weak differentiation from cancellation across rows. Closed-loop error propagation and seed causality need later controlled interventions. | Findings established, causal ranking open. P1 B1; competing data/seed interventions P2. `offline_data.py:71–98,118–183`, `offline_learning.py:61–124,157–206,304–350`. Kostrikov, Peng, Ross. |
| H15 · Selective presentation could turn descriptive tails or historical anecdotes into causal claims. | Seed 1 strongest in three recipes, but SAC alone has different training data and initialization mechanism. Corrections to M1 attribution, historical failed checks, revealed banks and heterogeneous offline contrasts show the risk. | A second reader should reproduce every headline from a named ledger, denominator and bank. Reject any slide that uses a conditional scenario interval as a training-seed interval or attributes aim to pre-release behavior on different starts. | P0, established reporting constraints. A27/A28 remain open for the presentation team. `results/m3_final/verify.py:116–142`, `results/m4_final/verify.py:18–96`. Agarwal. |

H11's complete backlog includes stopping/variable advance, pure evasion, mixed opponents, more aim candidates and causal optimal-control keepers, physical reset/speed/acceleration/reach perturbations, separate tackle and save radius, reaction delay, dive/recovery, catch/parry/rebound, stamina, ball size/height/gravity/spin/friction/deflection and follow-up shots, defenders/passing/fouls/full pitch, learned opposition/self-play, alternative algorithms, asymmetric goal/time/dense rewards and observation/history variants. The original reference learning positive control, Smurve repair or pregenerated trajectories and a distinct late-reversal surrogate remain historically deferred. Each would change the estimand or require evidence and budget beyond the accepted comparison. All specific register entries remain in force.

### Action-by-action decision at handoff

| Action | Present disposition and dependency |
|---|---|
| A01 | Complete. Six original online endpoint hashes, optimizer members, six ledgers and restore aliases verified. |
| A02 | Complete. Frozen M4 dataset, source, partition and file hashes checked. |
| A03 | Complete. Endpoint fit files and optimizer-state evidence authenticated; matched init and row-stream receipts. |
| A04 | Complete. D1/D2 integrated before Gate A. Final ledger counts and three backup packages verified. |
| A05 | Evidence handoff delivered for Coordinator 03 challenge. Publication confers no scientific acceptance. |
| A06 | Step counts, α, sampled entropy and current-policy Q aggregates reconciled from saved logger values. Early statewise history unresolved. |
| A07 | Endpoint and input identities verified, static B probes proposed. No reconstructed early checkpoints. |
| A08 | Historical M2 ledger, A34 action/GAE, discovery/retention and four transition-review findings reconciled. Official trajectory mechanism open. |
| A09 | FIFO rule, first successes and episode exposure reconciled. Historic sample IDs and replay dumps unavailable in inspected inventory. |
| A10 | Representation, actuator stages and symmetry audited. Counterfactual cost of asymmetry unresolved. |
| A11 | Sparse/discount math and rejected shaping reconciled. No new utility/penalty comparison. |
| A12 | Pursuit/release geometry below; causal aim test conditional C. |
| A13 | Existing calibration and sensitivity synthesized. Source downloads and external validity bounded. |
| A14 | Deferred. Existing sensitivity changes rankings; a new parameter perturbation requires an independent rationale. |
| A15 | Mohzak's one-document design received and identified at exact SHA. Coordinator 03's independent acceptance pending. |
| A16 | Blocked pending review and separate approval. Mechanical seam, 6,000/12,000 encounter proposals and comparator remain unexecuted here. |
| A17 | Reactive timing and simple evasion deferred as separate factors behind A15. |
| A18 | Konark read-only review independent and nonblocking. Existing brief is an assignment; no new result inferred. Packaging issue available for challenge. |
| A19 | M0 fixture and reference-score boundaries reconciled. Learning reproduction/Smurve work deferred. |
| A20 | Conditional fresh-start C design below. No scenario reserved or instantiated here. |
| A21 | Preserve candidate SAC α-start study. High cost, contingent on stronger question and separate authorization. |
| A22 | Preserve single-factor PPO candidate. A1/A2/B1/B2/B4 positives and A34 negatives constrain selection. No λ sweep. |
| A23 | Compute/exposure/seed arithmetic complete. Crossed seeds, longer runs, UTD and equal-compute experiments deferred. |
| A24 | Other reward, feature, actor/critic and replay interventions deferred. No reason to resurrect rejected distance reward. |
| A25 | Different mixtures, phase weighting, size, BC warm starts and robustness fits deferred behind B. |
| A26 | Entire H11 mechanics backlog retained; no new default. |
| A27 | Essential, independent presentation workstream. Existing figure/claim map in §K. |
| A28 | Essential, final review and rehearsal pending with the team. |
| A29 | Global and behavior/phase weights reconciled. Fixed-actor gradient comparison recommended B1. |
| A30 | Extrema and Bellman implementation checked. Row incidence, ranking and residual decompositions proposed B1. |
| A31 | Interception/save decomposition, phase RMSE and survivor denominator reconciled; future policy-induced release geometry conditional C. |
| A32 | Paired actor init and row-stream hashes verified. Crossed initialization/stream/critic design deferred. |
| A33 | Same-start submitted-action conflicts and episode/row imbalance quantified. Causal mixture/coverage and closed-loop shift unresolved. |
| A34 | Complete. Original, nested, restored and loose diagnostic artifacts authenticated. See §B and Appendix 3. |

## E. Implementation audit

**1. Clean collection is not portable as committed (A05/A18/H12).** At `src/football_rl/offline_collect.py:108–115`, `ZipFile(root / "results/m2_action_sandbox.zip")` is unconditional, before the preserved exclusion snapshot is checked. At lines 148–150 the collector creates the output directory before inventory and scheduling. The integrated Git tree contains `results/m2_action_sandbox/` but no ZIP at that path. In a clean checkout this open necessarily raises FileNotFoundError, potentially leaving an empty output directory. The owner's primary checkout contains the ZIP, 1,358,290 bytes, SHA-256 `71d4209bea26682492b9a73e902c02602705d7e418caeca591f5baf09f444800`. All 25 entries used in `results/m4_dataset/inventory.json` hash identically in the local ZIP and expanded Git tree. Existing saved C1, fitting from frozen data, and D1 analysis do not require recollection. A future portability repair could prefer the committed member tree and compare its exclusion set with the signed-off receipt before any collection. This is a source deduction and byte check. No failure was induced. [Collector](../../src/football_rl/offline_collect.py#L100) · [Frozen inventory](../m4_dataset/inventory.json)

**2. Reference and enhanced physics.** Original `gym-env/gym_env/envs/penalty_shot.py:98–156` applies clipped scalar controls, old-counter acceleration, wall/streak rules and strict goal/contact tests. `reference.py:25–76` preserves these mathematical fixtures with six numeric features; original neural encoding used 47 scalars. Enhanced `env.py:61–88,206–280` clips to the Box, divides by max(1, norm), acceleration-limits the desired velocity, projects at field bounds and uses a linear segment for event ordering. Start overlap takes priority. Release threshold and deadline use the incoming state, and adaptive target selection uses the incoming keeper. On a release step contact with the flying ball is a save. `geometry.py:11–73` finds earliest swept-disc entry and first plane crossing. Strict in-post goal wins ties within tolerance, contact wins an exit/post tie. Termination and horizon truncation are separate. This combination explains why counting released shots rather than all encounters changes the denominator. [Environment](../../src/football_rl/env.py#L206) · [Event geometry](../../src/football_rl/geometry.py#L11)

**3. Observations, information and independence.** `env.py:117–148,172–204` gives every keeper the same scaled attacker/keeper/ball positions and velocities, phase and clock. While in possession, attacker/ball features coincide. Release depth, speed of the future shot, target and steering parameters are latent. A memoryless keeper has a partially observed control problem. Past motion could reveal some dribble phase but not an independent aim draw. The adaptive attacker sees the keeper at release. `opponents.py:9–66` separates parity-balanced direct/dribbling banks from an independent adaptive bank. `training.py:159–169,174–225` seeds policy/action space, then overrides the queued scenario stream. Same stream gives matched scenario prefixes, not identical encounter count or trajectories. Evaluation uses deterministic actions, separate envs and fixed endpoints. Official RNG/parameter guards surround development (§B); revealed dev and final banks are unsuitable for new selection. [Training](../../src/football_rl/training.py#L159) · [Official guards](../../src/football_rl/official.py#L193)

**4. Online algorithms.** Inspected the installed primary `.venv/lib/python3.11/site-packages/stable_baselines3/` version 2.7.1 and repository wrappers. All 64 installed SB3 Python module digests match the local wheel RECORD. Ordinary A0 samples a Gaussian and clips at the interface. A1 bounds its mean; both can issue many latent draws with the same command. A latent score can define a valid policy gradient through a deterministic actuator; treating that Gaussian density as the *submitted Box density* would be wrong. A2/B3 `ppo_actions.py:23–52,64–97` stores the actual preimage u, scores log p(u) minus the summed tanh log-Jacobian, evaluates transformed entropy by 32-node Gauss–Hermite integration and retains u even if tanh rounds to ±1. `ppo/ppo.py:205–280` standardizes advantages within minibatches, clips likelihood ratio at 0.95/1.05 in B3, monitors approximate reverse KL, stops an epoch loop if the batch exceeds 1.5×.03 and clips the joint policy/value gradient norm at .5. `common/buffers.py:403–439` uses episode starts and bootstraps at rollout boundaries. `common/on_policy_algorithm.py:234–246` handles time-limit final observations separately. Entropy, ratio clipping and radial command projection are three distinct quantities. [Transformed policy](../../src/football_rl/ppo_actions.py) · [Pinned PPO](https://github.com/DLR-RM/stable-baselines3/blob/v2.7.1/stable_baselines3/ppo/ppo.py#L205)

SAC samples unit-Box tanh actions, includes the epsilon-stabilized squash correction and uses a deterministic tanh-mean for evaluation. `common/distributions.py:207–261` and `sac/sac.py:169–190,213–302` identify the exact convention. Warm-up selects random actions for the first 512 interactions. `common/off_policy_algorithm.py:335–354,382–407,449–506` stores the buffer action, swaps the terminal observation back in across vectorized auto-reset, then samples uniform replay. `common/buffers.py:247–325` stores done and timeout flags separately. The one-step critic target is `r + .99 (1−done_effective) [min Q_target(s′,a′) − α log π(a′|s′)]`. Critics use twin squared errors, Polyak .005 each step; actor minimizes `α log π − min Q`. Soft Q includes future entropy bonuses and can exceed external ±1 with correct implementation. IQL uses a different external-return objective. [Pinned SAC](https://github.com/DLR-RM/stable-baselines3/blob/v2.7.1/stable_baselines3/sac/sac.py#L213)

**5. Offline learning.** `offline_data.py:71–98,101–183,274–310` allocates common four-behavior starts and additional greedy-only starts; partition is by start, across behaviors, with historical IDs excluded. Stored arrays have 120 unique starts, disjoint splits, aligned next observations inside episodes, correct sparse outcomes. `offline_collect.py:171–202` records the submitted action before the actuator and final observation before reset. `offline_learning.py:61–97` uses Gaussian interior density and the correct lower/upper Gaussian tail mass at exact boundaries. Deployment clips the location. `offline_learning.py:100–124,157–206` fits V to an asymmetric squared residual (τ=.8) against detached min target Q on behavior actions, then uses newly updated V for capped `exp(3(Q−V))` with cap 100. Q regresses onto detached `r+.99(1−terminated)V(s′)`; Polyak follows the joint optimizer step for the two critics. The target-Q range in diagnostics is the **minimum of two target-network predictions on dataset actions**, distinct from the one-step regression target y. Masking termination permits timeout bootstrap; the recorded dataset has zero timeouts. `offline_learning.py:254–350` selects training rows uniformly with replacement; validations are monitoring-only and all six endpoints are fixed at update 5,000. Method pairs share initial actor/row stream, IQL separately seeds its critics. [Dataset logic](../../src/football_rl/offline_data.py#L71) · [Losses](../../src/football_rl/offline_learning.py#L180) · [Diagnostics](../../src/football_rl/offline_learning.py#L217)

**6. Evaluation and statistics.** `evaluation.py:140–179` and `results/m4_final/verify.py:18–96` define resolved prevention as (S+I+M)/(G+S+I+M), conditional shot save as S/(G+S+M) for these shot-only misses, and mean resolved external return as 2p−1. Technical truncations leave the resolved denominator; there were none. Conditional saves compare different survivor populations when a policy changes I. `results/m3_final/verify.py:116–142` and the M4 verifier pair scenario IDs and stratify IID direct/dribbling equally. Do not count the three outcomes on one ID as three independent scenarios. Official eval authenticity establishes what happened on these banks. Published final outcomes were visible before detailed M4 design; the fixed within-M4 contrast retains its interpretation, while a new confirmatory comparison needs fresh data.

## F. What comparable research establishes

The studies differ in observation modality, opponent responsiveness, reward density, policy class and compute. A claim of common synchronized early SAC collapse would require comparable all-seed, time-aligned, initialization-to-trough curves and a mechanism intervention; none of the sources inspected supplies that comparison. Budgets below are the unit used by the cited experiment. Some sources report multiple tasks or training stages, for which a single interaction number would mislead.

| Primary source | Actual experiment and evidence | Transfer to this investigation |
|---|---|---|
| Schulman et al., *Proximal Policy Optimization Algorithms* (2017) | Repeated minibatch optimization on on-policy rollouts, clipped probability ratios. Fig. 3 compares continuous-control tasks at 1M steps per task. The authors compare surrogate choices and other optimizers. | Validates the surrogate design question. It gives no reason to expect interception in 204,800 steps at clip .05 with our actuator. [Paper, §§3–6](https://arxiv.org/pdf/1707.06347) |
| Schulman et al., *High-Dimensional Continuous Control Using Generalized Advantage Estimation* (2015 preprint, ICLR 2016) | Locomotion/control experiments using exponentially weighted TD residuals with learned baselines and trust-region optimization. Changing λ trades bias from V against variance from longer returns. | A value-fit problem motivates measuring phase errors. The A2 fixed-trajectory results are stronger local evidence against a general λ increase. [Paper](https://arxiv.org/abs/1506.02438) |
| Haarnoja et al., *Soft Actor-Critic* (ICML 2018) and *Soft Actor-Critic Algorithms and Applications* (2018) | First work studies stochastic maximum-entropy off-policy control and sensitivity to relative reward scale. Later work introduces the dual temperature adjustment and compares learned/fixed temperature on Gym continuous control and real robots. Hopper Fig. 1 spans 1M steps; Humanoid up to 10M. | The studies justify the scale mechanism and a one-factor α study. The original and later SAC variants have different value/temperature implementations. Neither identifies the cause of our three-seed trough. [Original](https://proceedings.mlr.press/v80/haarnoja18b.html) · [Automatic temperature](https://arxiv.org/pdf/1812.05905) |
| Björck, Gomes & Weinberger, *Is High Variance Unavoidable in RL?* (ICLR 2022) | Pixel-based actor–critic continuous control. Poor early outlier runs accounted for much variance. Controlled investigations implicated saturating nonlinearities and feature normalization helped; initialization and initial exploration did not explain their outliers. Fig. 1 used 40 baseline seeds per task on the five high-variance DeepMind Control tasks, one million frames per run. Some outliers never recovered. Our three deterministic development curves all recovered above their first trough. | Important counterexample to blaming seed initialization by default. Our 14-vector, small networks and all-seed decline differ. No copied normalization remedy. [Published paper, §§2–4](https://www.cs.cornell.edu/gomes/pdf/2022_bjorck_iclr_variance.pdf) |
| Nikishin et al., *The Primacy Bias in Deep Reinforcement Learning* (ICML 2022) | Atari 100k and DeepMind Control. Manipulated early training/data reuse; periodic network resets with replay retained improved behavior. In the paper's SAC setting resets were spaced 200k steps apart. | Demonstrates causal effects of learning history under those controls. Our endpoint-only data cannot identify network primacy independently of state visitation or FIFO exposure. [Paper](https://proceedings.mlr.press/v162/nikishin22a/nikishin22a.pdf) |
| Matheron, Perrin & Sigaud, *The Problem with DDPG* (2019 preprint, ICANN 2020) | Sparse deterministic continuous task with a deadlock between near-flat critic and deterministic actor. Analysis shows failure can persist even after rewarded samples become available. | A logical counterexample to “one success must fix learning.” PPO has sampled policy gradients; SAC has entropy and stochastic action evaluation. No DDPG theorem transfers directly. [Paper](https://arxiv.org/abs/1911.11679) |
| Raffin, Kober & Stulp, *Smooth Exploration for Robotic Reinforcement Learning* (CoRL 2021, proceedings 2022) | PyBullet plus three real systems, including quadruped, tendon-driven robot and RC car. State-dependent noise with periodic resampling changes the smoothness/performance trade-off; includes wall-time comparisons on hardware. | Supports measuring direction persistence under acceleration. Adding correlated noise after a PPO action would change the trajectory distribution and invalidate naïve likelihood accounting. [Paper](https://proceedings.mlr.press/v164/raffin22a.html) |
| Engstrom et al., *Implementation Matters in Deep Policy Gradients* (ICLR 2020); Andrychowicz et al., *What Matters for On-Policy Deep Actor-Critic Methods? A Large-Scale Study* (ICLR 2021, preprint titled *What Matters In On-Policy Reinforcement Learning?*) | PPO/TRPO continuous-control ablations separate implementation choices from nominal algorithms; the second study spans more than 250,000 trained agents across its experiments. Coupled choices affect apparent rankings. | Motivates reporting B3 as a bundled recipe, matching actual optimization work and choosing one prospective factor. Large implementation studies do not select a winning setting for our sparse task. [Engstrom](https://arxiv.org/abs/2005.12729) · [Andrychowicz](https://arxiv.org/abs/2006.05990) |
| Ng, Harada & Russell, *Policy Invariance under Reward Transformations* (ICML 1999) | MDP result for potential-based shaping plus learning examples. Telescoping reward differences can preserve optimal policies under boundary assumptions; arbitrary distance terminal reward lacks this guarantee. | Direct mathematical applicability to the wrapper. Finite-budget learning speed can differ in either direction as our historical paired runs illustrate. [Paper](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf) |
| Mania, Guy & Recht, *Simple Random Search Provides a Competitive Approach to Reinforcement Learning* (NeurIPS 2018) | Random search over simple policies on benchmark continuous-control tasks, with sensitivity to seeds and sample budget. | Simple controls are serious comparators. Our rush policy also embeds actuator and ball-flight knowledge; its result measures a different information/engineering budget. [Paper](https://arxiv.org/abs/1803.07055) |
| Kostrikov, Nair & Levine, *Offline Reinforcement Learning with Implicit Q-Learning* (ICLR 2022) | Expectile value estimation, in-dataset action evaluation and advantage-weighted extraction on D4RL. AntMaze experiments test expectiles/stitching up to 1M gradient steps. Imitation was competitive in some Kitchen/Adroit settings. | Explains how IQL can exploit heterogeneous behavior; no dominance theorem over BC for 96 training starts, 5,000 updates or a nearly uniform weighting. [Paper, §§4–5](https://arxiv.org/pdf/2110.06169) |
| Peng et al., *Advantage-Weighted Regression* (2019); Ross, Gordon & Bagnell, *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning* (AISTATS 2011) | AWR fits a weighted behavioral policy using supervised objectives on collected data. DAgger explicitly queries expert labels on learner-visited states in sequential prediction, including simulated driving. | Weights multiply score vectors, so gradient cancellation matters. The closed-loop distribution-shift mechanism has evidence elsewhere. Our fixed dataset has no expert labels at arbitrary policy-induced states. [AWR](https://arxiv.org/abs/1910.00177) · [DAgger](https://arxiv.org/abs/1011.0686) |
| Cobbe et al., *Quantifying Generalization in Reinforcement Learning* (ICML 2019); Agarwal et al., *Deep Reinforcement Learning at the Edge of the Statistical Precipice* (NeurIPS 2021) | CoinRun compares held-out levels across finite sets up to 16,000 levels at 256M steps. Agarwal et al. analyze few-run benchmark uncertainty and stratified estimates. | New starts and changed opponent rules are distinct shifts. Scenario pairing helps conditional precision; no resampling of 500 scenarios creates extra training seeds. [CoinRun](https://proceedings.mlr.press/v97/cobbe19a/cobbe19a.pdf) · [Statistical study](https://arxiv.org/abs/2108.13264) |
| Kurach et al., *Google Research Football* (AAAI 2020) | Full team football and 11 Academy scenarios; five seeds and 50M steps per Academy scenario, substantially larger for full games. Benchmarks include shaped and sparse scoring with discrete actions. | Useful football environment and sparseness comparator. Its scoring, control resolution and opponent interactions differ from keeper velocity control. [Paper and appendix](https://arxiv.org/pdf/1907.11180) |
| Huang et al., *Creating a Dynamic Quadrupedal Robotic Goalkeeper with Reinforcement Learning* (IROS 2023) | Isaac Gym/Mini Cheetah. PPO trains sidestep, dive and jump controllers with tracking/imitation terms and randomized dynamics at 1 billion simulator steps **per skill**, then a planner responds to a flying ball. Experiments include physical interceptions. | Genuine goalkeeper task with very different reward and information: the ball is already incoming. It cannot test sparse pre-release pursuit or explain our PPO retention pattern. [Primary paper, §§III–V](https://hybrid-robotics.berkeley.edu/publications/IROS2023_Dynamic_Goalkeeper_RL.pdf) |
| Haarnoja et al., *Learning Agile Soccer Skills for a Bipedal Robot with Deep Reinforcement Learning* (Science Robotics 2024) | Simplified competitive 1v1 with 20 actuated joints, simulation training and hardware transfer. Targeted randomization, perturbations and control frequency supported successful transfer. | Demonstrates interacting policies can acquire tactical behavior. Embodiment, training curriculum, opposing policy and evaluation differ. No budget-matched collapse comparison verified. [Paper](https://arxiv.org/abs/2304.13653) |
| Shafizadeh et al., *Informational Constraints on Interceptive Actions of Elite Football Goalkeepers in 1v1 Dyads* (online 2015, journal 2016) | Digitized 42 direct-shot actions, 20 goals/22 saves among 20 Premier League keepers. Closing longitudinally and movement timing were associated with successful interceptions of shots. Observational, shot-conditioned design. | Supports closing speed/time-to-contact as kinematic descriptors. Does not identify an unconditional optimal rush, feasible pre-shot tackle radius, or a causal effect of rushing. [Study](https://pubmed.ncbi.nlm.nih.gov/26652039/) |
| Sharma, Singla, Gupta & Rout, IIT Kanpur CS698R project (2021) | Lateral bar vs steered puck. PPO/DDPG/TD3 reported; greedy reached the ceiling on the published trivial-policy comparisons. Sine/Smurve keepers trained 20/75 epochs; reported best test mean over 100 episodes. Multiple competitive-training curves oscillate. | Closest lineage for strong baselines but different mechanics and checkpoint estimand. Nine empty tracked logs and no authenticated SAC score preclude a seed-matched causal comparison. [Pinned repository](https://github.com/Exploration-Lab/CS698R-Project-Penalty-Shot-Keeper-6/tree/c70199b72f7ac15f4c0ec2b45b736d41036eb08e) |

Course-private captions, lecture slide files, PPO/SAC Walker and IQL teaching notebook records, and the completed HW3 Pendulum/imitation materials were consulted locally. Presentation with explanatory graphs and team participation is consistent with the course guidance and scheduled project format. Algorithms, budgets, seeds, gates, reach and opponent rules are team decisions. No private slide, caption, image or student solution is reproduced. Missing historical W&B histories, unavailable independent chat reports, and heterogeneous studies limit claims about prevalence. This is a targeted primary-source review, not a systematic frequency estimate.

## G. Reconciled numerical evidence

### Official online learning and SAC temperature

Each value below uses the same 100 saved development outcomes (50 direct, 50 dribbling), at 0 then every 20,480 interactions up to 204,800. A deterministic untrained network achieved a stationary-like score in some cells; matching the score of stationary (35% on development) does not establish matching commands.

| Run | Dev prevention % | Dev interceptions / 100 |
|---|---|---|
| ppo-s0 | 35, 37, 31, 35, 34, 36, 40, 45, 46, 50, 51 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 |
| ppo-s1 | 36, 34, 34, 34, 35, 36, 37, 42, 42, 43, 43 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 |
| ppo-s2 | 36, 38, 36, 37, 38, 34, 36, 42, 42, 45, 45 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 |
| sac-s0 | 36, 14, 35, 38, 33, 40, 36, 42, 47, 45, 53 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 |
| sac-s1 | 38, 10, 41, 53, 59, 58, 62, 75, 67, 73, 66 | 0, 0, 2, 9, 15, 11, 13, 20, 19, 22, 15 |
| sac-s2 | 43, 7, 34, 45, 51, 46, 51, 47, 50, 46, 52 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2 |

| Run | Completed | Last row | Steps in last row | Train I | First completed transition | Train s | Dev s |
|---|---|---|---|---|---|---|---|
| ppo-s0 | 4578 | ongoing | 8 | 0 | — | 96.21 | 10.55 |
| ppo-s1 | 4582 | ongoing | 7 | 0 | — | 83.07 | 9.01 |
| ppo-s2 | 4599 | ongoing | 32 | 0 | — | 88.15 | 9.28 |
| sac-s0 | 4549 | ongoing | 10 | 0 | — | 782.55 | 13.06 |
| sac-s1 | 4987 | ongoing | 55 | 464 | 33957 | 694.23 | 10.26 |
| sac-s2 | 4596 | ongoing | 25 | 0 | — | 720.64 | 11.06 |

| Run | Training interceptions in consecutive 20,480-step bins |
|---|---|
| sac-s0 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 |
| sac-s1 | 0, 2, 33, 19, 43, 36, 74, 82, 88, 87 |
| sac-s2 | 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 |

Normalized development trapezoidal AUC averaged .3873 PPO and .4497 SAC. SAC minus PPO by paired seed was −.0225, +.1735, +.0360. The all-seed difference was +.0623; omitting seed 1 gives +.00675. Final IID SAC minus PPO was +3.5, +40.3, +13.8 percentage points. Describing the best seed alone would change the scientific question.

**What can be recovered without a checkpoint.** With one gradient step per interaction after 512 warm-up interactions, the first post-training record has 19,968 temperature Adam steps; each final checkpoint has 204,288. SB3 optimizes ℓ=log α with loss `Lα = −ℓ mean(log π + h*)` and `h* = −2`. If Adam's normalized step stayed −.0003, α after 19,968 steps would be exp(−5.9904)=.00250266; the logged values are .002706/.002683/.002717. This is a scale check, not a deterministic solution to Adam's moment recursion. The initial value 1 is configured; the step-zero diagnostics dictionary is empty. Logged α on each one-update call is the **pre-temperature-update coefficient**. The optimizer counter includes that update. A continuous time series cannot be reconstructed.

For α ≠ 1 the two scalars on the same training call imply `H_batch = Lα/log(α) + h*` nats for the sampled Box density. The actor loss then gives `mean min Q(s,aπ) = −α H_batch − Lactor`, evaluated on those actor actions after the critic step. This inversion works here because gradient_steps=1; dividing two separately averaged epoch summaries would generally be invalid. At 20,480, H_batch = .6595/.5336/.7001, or 2.6595/2.5336/2.7001 above target. Corresponding critic means were −.5950/−.4682/−.3926. These are 64 sampled replay states/actions per logged update, distinct from the fixed deterministic development bank, the Bellman target and entropy of physical velocity. Negative differential entropy later is permissible. Neither the data nor the scalar inversion measures the whole early replay population, cleanly locates onset, or identifies cause. Appendix 2 includes all 30 tuples and PPO KL/clip/value summaries.

Seed 1 resolved 4,987 encounters against 4,549/4,596 for SAC 0/2 at the same interaction budget. Interceptions can shorten an encounter relative to allowing that same possession to continue. Averaging only realized contacts versus realized goals across different scenarios can reverse that intuition; §G's duration appendix displays this selection directly. The seeds jointly change initialization, action noise and scenario stream. Within the same seed, episode length changes the number of exposed starts. Shorter episodes, first success and repeated success can be both cause and consequence of changing behavior.

The FIFO gives a partial replay reconstruction. At T=40,960/61,440/102,400/143,360/204,800, seed 1 had 2/35/97/203/363 interception-terminal transitions in the last min(T,100,000) transitions. Counting ledger terminal times in `(max(0,T−100000),T]`, a uniform 64-draw minibatch would contain at least one such row with probability `1−(1−k/N)^64`, respectively .0031/.0358/.0602/.1220/.2076. The earliest success was evicted by 133,957. This is the expected chance for a draw at those occupancy snapshots. It does not recover actual historical draws, nonterminal pursuit-state density, or which transition changed the actor. Final seed 2 also had two interceptions on the development reading, 21/1,000 IID and 12/500 adaptive despite none in training.

**Compute and fairness.** PPO used 100 rollouts ×10 epochs ×8 minibatches = 8,000 joint Adam steps and 2,048,000 optimizer rows per seed, with separate 128×128 policy/value heads. SB3 counts 1,000 epochs. SAC used 204,288 actor, 204,288 joint twin-critic and 204,288 temperature steps at batch 64, 13,074,432 replay rows sampled once per update and reused across losses, with 32×32 networks. Actor-step ratio 25.536; sampled row-use ratio 6.384. Sum of logged training segments was 2,197.42 s SAC versus 267.43 s PPO (~8.22×); evaluation has its own timers. Hardware, architecture and algorithmic work differ, so interaction matching answers a sample-budget question. Sums of process measurements do not give elapsed project time. Within the three policy-seed pairs the training prefixes share 4,550, 4,583 and 4,597 unique IDs including open tails, with divergence in the number of additional starts. The mean training time per seed was 89.1 s for PPO and 732.5 s for SAC. Neither endpoint establishes convergence.

### Offline learning, phase and outcomes

The fixed dataset contains 300 episodes from 120 starts. Train has 240 episodes/96 starts/9,245 rows; validation 60/24/2,188. Scenario IDs have zero train-validation overlap and no intersection with the recorded historical exclusion list. Training demonstrations prevented 154/240 (64.17%) including 32 interceptions; validation 31/60 (51.67%) including six interceptions, all dribbling. There are 7,990/1,255 pre-release/flight training rows and 1,841/347 validation rows, using incoming observation phase. Release decisions are pre-phase on this definition. Uniform row sampling upweights long behaviors: random is 20% of train episodes and 22.52% of rows; greedy is 40% and 37.67%. This changes the effective objective even if behavior labels are never input.

At common starts, the four behaviors share exactly the same 14-vector. The table compares their stored submitted action vectors at step 0, once per start. Euclidean command distance 0.5 is a descriptive threshold in Box units, not a physical displacement. This directly establishes label conflict at reset, while its effect later in trajectories remains unmeasured.

| Partition | Greedy vs | Identical reset states | Mean L2 | Median L2 | L2 > 0.5 |
|---|---|---|---|---|---|
| train | rush | 48 | 0.1203 | 0.0989 | 0 |
| train | angle | 48 | 0.0675 | 0.071 | 0 |
| train | random | 48 | 1.2308 | 1.2575 | 46 |
| validation | rush | 12 | 0.1316 | 0.1002 | 0 |
| validation | angle | 12 | 0.0621 | 0.0568 | 0 |
| validation | random | 12 | 1.2046 | 1.1901 | 10 |

All six endpoints used 5,000 updates ×128 rows, 3.84M training-row uses across fits. BC used one Adam per update and IQL three, hence 60,000 steps across the six. Recorded initial actor digests and row-index digests match within each seed pair; changing seed changes initialization, sampled rows and the IQL critic initialization. Near-uniform weights do not force equal gradients: `g_w−g_1=−mean[(w−1)∇log pθ(a|s)]` at a fixed actor, and training evolves different actors through Adam. ESS/N = `(Σw)²/(N Σw²)`. Average train/validation ESS fractions .988437/.979509 and median weights .981/.979 coexist with zero cap hits, nonuniform tails and stronger phase-specific differentiation. For example, seed 0 training greedy pre-release ESS/N .999 versus rush flight .870. Whole-endpoint target Q minima −1.648516/−1.387479 on train/validation violate the feasible external-return lower bound. A neural value predictor has no architectural range constraint. Min/max alone give neither incidence nor the size of the affected gradient.

| Endpoint | Partition | Rows | NLL | RMSE | ESS/N | Target Q range | Weight quantiles |
|---|---|---|---|---|---|---|---|
| bc-s0 | train | 9245 | 0.6188 | 0.3318 | — | — | — |
| bc-s0 | validation | 2188 | 0.6581 | 0.3381 | — | — | — |
| bc-s1 | train | 9245 | 0.674 | 0.3423 | — | — | — |
| bc-s1 | validation | 2188 | 0.7114 | 0.3485 | — | — | — |
| bc-s2 | train | 9245 | 0.6284 | 0.3333 | — | — | — |
| bc-s2 | validation | 2188 | 0.6717 | 0.34 | — | — | — |
| iql-s0 | train | 9245 | 0.6263 | 0.3331 | 0.987998 | [-1.4576, 1.0059] | [0.2253, 0.9512, 0.9987, 1.029, 2.4615] |
| iql-s0 | validation | 2188 | 0.6659 | 0.3393 | 0.981273 | [-1.2434, 0.951] | [0.2046, 0.9375, 0.9963, 1.0408, 2.5099] |
| iql-s1 | train | 9245 | 0.6984 | 0.3475 | 0.988486 | [-1.3792, 1.0115] | [0.1784, 0.9168, 0.9504, 0.9792, 2.2781] |
| iql-s1 | validation | 2188 | 0.7509 | 0.3559 | 0.980371 | [-1.2298, 0.9589] | [0.1475, 0.9044, 0.9501, 0.9875, 2.5823] |
| iql-s2 | train | 9245 | 0.6399 | 0.3355 | 0.988825 | [-1.6485, 1.1313] | [0.18, 0.9572, 0.9928, 1.0186, 2.4506] |
| iql-s2 | validation | 2188 | 0.6924 | 0.3436 | 0.976884 | [-1.3875, 0.9951] | [0.2319, 0.9464, 0.9914, 1.0269, 3.2218] |

Endpoint validation greedy pre/flight RMSE was .116/.276 BC and .109/.346 IQL; rush .141/.448 BC and .136/.510 IQL. Across final IID, IQL averaged 12.33 additional interceptions and 39 fewer saves per 1,000 compared with BC (net −26.67 preventions). These summaries use different state distributions: on-policy release geometry is absent from endpoint fit diagnostics. Validation NLL/RMSE alone would favor the wrong seed in some comparisons. Aggregating revealed final scores to pick a checkpoint is invalid.

| Population | Distinct IDs | Seed differences pp | Mean pp | Conditional 95% pp | Seed SD pp |
|---|---|---|---|---|---|
| iid | 1000 | -8.80, 4.20, -3.40 | -2.67 | -4.24 to -1.10 | 6.53 |
| adaptive | 500 | -5.80, 5.20, 0.20 | -0.13 | -1.47 to 1.20 | 5.51 |
| direct | 500 | -14.40, 3.80, -4.40 | -5.00 | -7.12 to -2.88 | 9.11 |
| dribbling | 500 | -3.20, 4.60, -2.40 | -0.33 | -2.65 to 1.99 | 4.29 |

Paired difference is IQL minus BC in percentage points. First average the three paired seed differences at each scenario ID. Compute means/variances within each 500-ID opponent stratum, combine IID with equal weights, then use mean ±1.96×SE. Displayed seed SD is the sample SD of the three paired rates. The interval is conditional on these six learned endpoints and this dataset, distinct from uncertainty over retraining. The adaptive interval spanning zero establishes neither equality nor absence of an effect.

The expected per-encounter demonstrator mixture is .4 greedy + .2 rush + .2 angle + .2 random on the same IDs. This gives 62.68% IID and 22.24% adaptive. BC averaged 58.33%/12.07%, IQL 55.67%/11.93%, with seed 1 of both methods beating the IID mixture. A mixture chooses one controller per encounter. Averaging command labels can produce a different closed-loop trajectory. Seed 1's cross-method ranking is descriptive; SAC uses different networks, training inputs and random draws. Holding all but initialization or stream fixed in new fitting would require Gate D.

### Geometry, calibration and opponent response

For a continuous central straight approach with attacker at x=8 m moving 4 m/s, keeper at x=23.5 m from rest accelerating toward the attacker at 8 m/s² to a cap of 4.5 m/s and reach .7 m, top speed occurs at .5625 s. Distance closed thereafter equals `(4+4.5)t−4.5²/(2×8)`. Contact requires 14.8 m closure, hence t≈1.89 s, after acceleration and within keeper bounds. Release at depths 12/10/8 m on a 25 m field occurs at 1.25/1.75/2.25 s. Only the last permits this contact before release in this simplified geometry. No simulator state was constructed. Lateral displacement, start velocity, bounds and discrete release timing can change the conclusion.

For a centered shooter at distance D from the goal plane and a stationary keeper disk of radius R at separation s>R along the axis, the tangent cone subtends half-angle asin(R/s). Its projected half-width on the goal line is `DR/√(s²−R²)` where tangent contact is before the goal. Advancing increases coverage but reduces time to intercept a fast shot near the keeper. A loose unrestricted travel bound starting at rest is `a t²/2` before speed saturation, then `vmax t−vmax²/(2a)`; adding reach gives an outer bound for arrival at the ball by time t, while walls and initial velocity can tighten or shift it. Failure of this necessary distance test at all flight times suffices for unreachability. Passing it supplies no guarantee of a feasible steering trajectory. The engineered rush heuristic uses causal flight information and finite candidate command search. It is a strong comparator with an explicit model prior.

Direct and adaptive have identical pre-release motion for fixed underlying physical latents and a common keeper trajectory/random stream until release. Adaptive chooses the most distant of five target segments from the incoming keeper only at release. The adaptive bank is a separate sample and IID also contains dribbling. Pre-release interception differences in that comparison cannot identify the aim rule. SAC-1 prevented 136/500 adaptive encounters. Of these, 103/136 were interceptions; among 397 released shots it saved 33 (8.31%). These denominators answer different questions.

Calibration used 128 World Cup matches, 3,172 shots, 165 flagged one-on-ones and 90 eligible open-play footed shots. Longitudinal depth differs from radial distance. Nominal yard conversion versus affine pitch mapping gives medians 8.18/7.83 m overall and 10.24/9.80 m among 13 central cases. Only 37/90 and 6/13 fall within the nominal 8–12 m modeled range. Venue dimensions and start of possession are unobserved. Zero aligned encounter starts prevent fitting reset distributions. Shot endpoints on saved shots can be contact points instead of intended aim. The fixed on-target target range and one combined disk are design choices.

Two Metrica matches yield 17 eligible motion clips, six near-ball shooter proxies and 14 planar flight proxies (median 20.48 m/s, 10th/90th 5.98/23.06); zero verified ground-flight clips. At 25 Hz, five- vs eleven-frame smoothing changes maximum keeper speed 4.40→4.17 m/s and median clip p90 acceleration 2.75→1.82 m/s². Neither estimates the human maximum. The notebook/manifest identify 131 StatsBomb and six Metrica pinned-file hashes. Same-author rerun repeatability and Gate A review of outputs provide different evidence from independent raw extraction. Provider attribution and permitted figure usage belong in slide review. [Calibration evidence](../m2_data_calibration.json) · [Executed notebook](../../notebooks/05_data_calibration.ipynb)

The saved 2,600 encounters cover a default 600 plus four 500-encounter changes. At reach .5/.7/.9 m, greedy prevention is 67/81/88% and rush 69/75/85% on 100 common development starts; the pair's ranking reverses at .5 m. Stationary changes 30/35/41% and angle 43/56/67%. At dt .025/.10 s greedy reaches 83/79%, rush 77/78%. This changes decision frequency, release threshold overshoot and sampled trajectories even with a swept-contact solver. If learning were compared across dt, discount per second and action-hold duration also need controls: `γ_new=γ_old^(dt_new/dt_old)` preserves the continuous discount rate. These empirical sensitivities concern the historical heuristics and starts only.

Mohzak's delivered design compares straight A0, genuine A1, timed A2, reactive unbaited A3 and commitment-conditioned A4. A4 requires signed heading ≥.315 rad, signed keeper lateral speed ≥1.5 m/s and change ≥.8 m/s during the bounded bait window. At 6 m/s, turn rate ≤8/6 rad/s makes a .35+.70 rad excursion take at least .7875 s; a .65 s entry window is insufficient to guarantee completion. Braking from 1.5 m/s laterally at 8 m/s² gives .141 m drift under ideal pure lateral braking, smaller than .7 m reach. These calculations show why activation, contact interruption and induction denominators matter. The cautious comparator has no empirical validation. A4−A2 tests two complete rules; A4−A3 and matched A1−A0 induction help separate response to bait from geometry. Coordinator 03 must assess the design independently; Mohzak's current block does not block this report. [Delivered design](https://github.com/assortedsphinx6/football-1v1-rl/blob/17306369d0039df66e982dbf9d2bd30f32ba7c8f/results/reactive_feint_v1/REACTIVE_FEINT_HANDOFF.md)

## H. Ranked diagnostics and decision value

| Rank | Question and information gain | Cost, prerequisite and stopping decision |
|---|---|---|
| 1 | Does IQL's state-local weighting rotate the actor gradient, particularly on rare flight rows? Same actor, same exact labels and same rows isolate the change of weights. Terminal-target checks also separate approximation from an objective implementation error. | B1 only, 6 offline checkpoints, 9,245 existing train rows each, single CPU, 15-minute cap. All inputs authenticated. A null result rules out a large endpoint gradient effect at tested states and is publishable. |
| 2 | Do the official PPO/SAC endpoints already emit different degrees of prospective closing command on identical observations? This separates action geometry from visited-state composition at an endpoint. | B2 optional, six online endpoint binaries, 9,245 fixed rows, 15-minute CPU cap. Requires local binaries, not merely the Git branch. A matched distribution rules out this simple endpoint explanation on dataset support. No conclusion about early SAC. |
| 3 | How much prevention is lost solely by changing the release aim rule? Compare identical pre-release states and fixed policy. | C1 only if independently authorized. Modest compute, new fresh-ID registration and a research-only harness. Gives a causal contrast for the intervention on the registered starts. |
| 4 | Is deterministic versus stochastic behavior responsible for an endpoint movement difference left open by B2? | C2 conditional on B2; one designated comparison, fixed endpoints, separate fresh IDs. A34 already covers historical A2 policies; duplicating it adds little. |
| 5 | Does reducing only initial SAC α alter early decline, or does one PPO exploration/optimization factor affect retention? | Competing D proposals. New training, checkpoints and exposure diagnostics required. Schedule, uncertain mechanism and three training seeds limit value before presentation. |
| Deferred | Crossed init/stream/critic seeds, more seeds, equal-compute budgets, replay resets, longer learning, altered mixture/phase weights, history or symmetry features, different rewards and physical mechanics. | No execution allocation. Reopen a single factor only when a measured discriminator and a separately approved question justify it. |

Saved-data calculations in §G and the appendices are Gate A. Forward passes/parameter derivatives are Gate B. Fixed-policy trajectories are Gate C. A prefix recreation still performs learning and belongs to Gate D. Changes to shared environment mechanics, including reactive steering, require a separate scientific decision.

## I. Exact proposed Gate B protocol · decision requested

**Primary authorization requested: B1 only.** B2 is an independently selectable option. Control and intervention below operate on the same fixed rows. No new scenarios, simulator instances, replay collection, validation-state inference, optimizer steps, checkpoint writes, reserved/development-bank access or policy selection are required. Budget for areas outside the chosen probe is zero.

**Inputs and reproduction contract.** Use integrated scientific source, pinned Python 3.11 / Torch 2.9.1 / SB3 2.7.1 / NumPy 2.2.6 on CPU, one Torch/BLAS thread. Bind each artifact to its full digest in §B before loading. Use `results/m4_dataset/transitions.npz` as recorded, require manifest SHA-256 `1486614c9bbe60b0105bcad2685a08fe27615c43ba9ae6ca0fc450ac3128b77b` and train partition digest `84371926b97bd2aa36d3d1f8ae773d0cd93b9ead74cd8be5ee5f68620c6abad9`. Select ascending file row indices with split=0. Check 9,245 rows, 240 episodes, 96 starts, phase counts 7,990/1,255 and no split crossing. Keep only these rows in the tensor inputs. Verify partitions from existing metadata without regenerating any schedule. Fresh-bank strategy for B is **zero** fresh IDs, because the estimand is conditional on the frozen rows. Run in a new scratch directory with SHA-checked inputs mounted/read as immutable. Capture exact interpreter, command, source/config hashes, input list, row-index digest, timings, before/after model hashes and forbidden-call counters.

**B1 · H14/H5, A07, A29–A33.** Load all three BC and three IQL endpoints (each `results/m4_fits/{bc,iql}-s{0,1,2}/checkpoint.pt`, §B) through a tensor-only reader and strict state load. Evaluate deterministic submitted command, censored per-row log likelihood, action squared errors and radial projection for both paired methods. For IQL compute both online critics at observed a, both target critics, V(s), V(s′), q=min target Q, y=r+.99(1−terminated)V(s′), signed y−Q1/2, twin disagreement, A=q−V and w=min(100,exp(3A)). Tabulate fraction/mean excess beyond ±1 separately for q, V, y, Q1, Q2. Terminal y must equal r, including its sign. Compute realized behavior return by reverse accumulation **within each complete episode**, explicitly label it as a behavior-return proxy. Report partitions of interest before inspecting output: all train; behavior × incoming phase; terminal/nonterminal, return sign, opponent and steps-to-terminal bins 0, 1–5, 6–20, >20. Output counts for empty/small groups. For the 48 common train resets rank w within scenario by each of the four observed behavior actions. Constant V(s) cancels in their pairwise log-weight differences unless capped. This distinguishes a locally flat ranking from cancellation across states.

Primary estimand for each IQL seed is cosine and relative difference `||g_w−g_1||/max(||g_1||,10⁻¹²)` for the **same endpoint actor** and full train partition. Compute each gradient as the mean of per-row `−w log pθ(a|s)` or `−log pθ(a|s)` at fixed θ; detach weights and concatenate actor parameters in named order, include scale parameters. Use autograd.grad only. Also report pre/flight and each of eight behavior-phase groups (11 groups including all), independently row-normalized and with n_group/N contributions. For zero norm (<10⁻¹²), report norm and mark cosine undefined. Use sequential batches of ≤512 rows, accumulate sums divided by the full group count. An identical-weight control w=1 must reproduce its unit-weight result within 10⁻⁶ relative error (absolute 10⁻⁸ for tiny vectors). Minibatch order is fixed. No parameter perturbation, optimizer step or empirical step-size choice.

**Decision rule fixed before execution.** A descriptive materiality threshold is cosine <.95 or relative difference >.20 in at least two of three IQL seeds for the whole-train comparison. A flight-only threshold crossing with weak global effect supports phase-local weighting; report it even if direction opposes the score difference. If all three whole-train comparators have cosine ≥.99 and relative difference ≤.05, materially different whole-train endpoint gradients are weakened for these rows. Intermediate or mixed outcomes stay unresolved. A constant rescaling can change relative norm while leaving cosine one, so report `||g_w||/||g_1||` and a secondary mean-normalized-weight gradient. A terminal-target mismatch is an implementation alarm; out-of-range predictions with correct y on terminal rows indicate approximation error in that check. None of these outcomes retrospectively explains all 5,000 updates.

**Acceptance and cap.** Confirm whole-train endpoint NLL, RMSE, q extrema and ESS/N against each recorded diagnostic (absolute tolerance 2×10⁻⁵ for reported means/ranges or 10⁻⁴ relative for sums); check each outcome group reconciles to its parent. One pass per endpoint over all 9,245 train rows for forward summaries (≤55,470 endpoint-row evaluations, plus IQL next-value evaluations and the specified gradient/control passes). Exactly three IQL checkpoints ×11 groups ×two objectives plus one full-train unit-weight numerical control per seed; mean-normalized/summed gradients follow by algebra. No BC gradients. One CPU worker, ≤2 GiB working memory and 15 elapsed minutes; stop on cap, mismatched digest, nonfinite values, changed parameters or any forbidden call. Save `provenance.json`, `groups.csv`, `within_start.csv` (aggregate rankings), `gradients.csv`, `bounds.csv`, `checks.json` and a short interpretation. No new binaries or per-row data in Git. A scientifically null result with complete counts is a successful probe.

**B2 · optional, H1–H5/H13, A06–A10.** Load exactly `ppo-s0/s1/s2` and `sac-s0/s1/s2` from the six §B ZIPs, isolated from any env constructor. Use identical fixed train observations in file order. For each endpoint evaluate deterministic actions at all rows, and eight Gaussian draws per row using a predeclared CPU generator seed 3316507 with common standard normals across policies. Compare transformed entropy (PPO quadrature and sampled negative log density; SAC sampled density), norm>1, per-component magnitude ≥.99, projected desired velocity and its dot product with the recorded unit vector from keeper to pre-action ball. Zero separation gets an explicit undefined direction. Compare actual recorded keeper velocity separately; it was generated by a demonstrator. On mirrored copies of the same observations reverse all lateral position/velocity components and reflect action y back. This is a static symmetry probe. For SAC report twin-Q disagreement at recorded actions and sampled policy actions separately, with soft-Q interpretation. PPO V is an external-return estimate, not the same target.

Primary B2 contrast is mean deterministic projected closing command in pre-release rows, SAC minus PPO separately for all three pairs, and seed 1 versus seeds 0/2 within SAC. If the seed-1 trait is state-local, expect its approach to exceed both other seeds; equal or smaller approach weakens that specific endpoint account. If many varied Box samples collapse to one radial direction, physical effective-action spread will be lower than componentwise spread. Report phase, behavior, per-seed means and p10/50/90. A same-architecture comparison with the mirror used twice must recover the original input/action to numerical tolerance. Cap 55,470 original deterministic rows, 55,470 mirrored rows, 443,760 stochastic row-draws, zero gradients, one CPU, ≤2 GiB/15 min. Save provenance/checks as in B1 plus `action_phase.csv`, `reflection.csv`, `critic_disagreement.csv`. Refuse any load requiring an environment. These endpoints cannot substitute for the unavailable step-zero/20,480 networks; the inputs are demonstrator states, not samples from historical SAC replay.

## J. Conditional Gate C and D designs · no allocations

All ranges and seeds below are *candidates*. Before authorization, statically check them against global historical manifests, M4 exclusions and Mohzak's `940…` reservations, and publish the protocol/runner hash. If they conflict, stop for a revised registration before generating a single ID. Use distinct diagnostic and fresh assessment ranges, deterministic per-ID nuisance draws, fixed policy order and unconditional reporting. Use endpoint hashes, fresh output directories, actual counters and budget stops. A fixture or acceptance failure invalidates the test; no adaptive reruns or bank substitution.

| Proposal | Control, one change, matched units | Primary estimand, falsifier and exact prospective cap |
|---|---|---|
| C1 · fixed aim policy, H7/H10 | Compare straight approach with presampled direct aim to identical straight approach with five-target adaptive selection at release. Fixed greedy, rush and all six M3 endpoints. Bind cloned physical latents and identical nuisance draws per ID; never compare independent bank labels as treatment. | Primary adaptive-minus-direct prevention for rush, paired by ID; all other keepers secondary. Diagnostic 64 IDs [950000000,950000064), fresh 128 [950001000,950001128), ×2 arms×8 keepers = 3,072 encounters max, 491,520 step cap at 160/encounter, one CPU ≤30 min. Require bit-identical pre-release states/actions and contact outcomes. Report paired discordance, exact denominators, conditional post-release saves and a paired CI. No reduction on fresh starts weakens the aim-specific harm hypothesis. Stop after diagnostic if pairing fails; no assessment without its separate release. |
| C2 · fixed-policy action sampling, H2/H13 | Only if B2 shows a meaningful deterministic/stochastic difference: same six official endpoints and same direct/dribbling starts, deterministic versus native sampled policy, fixed independent per-ID action-noise stream. Intervene on selection mode only. | Primary paired difference in median longest continuous ≥1 m/s pre-release approach per encounter for PPO (report each seed and their equal mean), secondary minimum gap, I, S and prevention. Two disjoint 64-ID sets [950010000,950010064), [950011000,950011064), balanced parity. 128×6×2=1,536 encounters, ≤245,760 steps, one CPU ≤20 min. No greater persistence or opportunity to contact under sampling weakens a deterministic-readout explanation. No reruns to alter a noise seed. |
| D1 · SAC initial α, A21 | Only after diagnostics and separate approval. Three fresh paired policy seeds 101–103, scenario streams 39101–39103, six 40,960-step cells, matched randomization within pairs. Control `auto` vs `auto_0.01`; identical target entropy −2, architecture, reward, γ, replay, optimizer and schedules. Fresh registered training-ID population, separate from M0–M4, e.g. [960000000,970000000); require allocation check. | **245,760 training interactions** maximum. Fixed 100 diagnostic starts [950020000,950020100) at 0/10,240/20,480/30,720/40,960 plus 100 fresh [950021000,950021100) once at endpoint: 3,600 eval encounters, ≤576,000 eval steps. Compare paired deterministic early AUC over 0–20,480 and worst decline, log actual H, α, Q-target components, arrival/prefix visits. A directional benefit requires positive paired early AUC in all three seeds and mean ≥5 pp; otherwise no consistent material rescue under this rule. Quantify reduced α by design separately from achieved entropy. One CPU ≤90 min; stop at caps even if null. |
| D2 · PPO one-factor study, A22 | Alternative, not an automatic second study. If evidence specifically implicates conservative surrogate clipping, compare frozen B3 clip .05 with .10 only. Same control across three fresh pairs 111–113 / 39211–39213, distinct registered training [970000000,980000000). Choose this *or* a separately justified valid-likelihood coherent exploration intervention; A2/B1 and frozen GAE make a generic λ sweep uninformative. | **614,400 training interactions** = six ×102,400. 100 diagnostic starts [950030000,950030100) at 0 and every 20,480, and 100 fresh [950031000,950031100) once at endpoint. 4,200 eval encounters, ≤672,000 eval steps. Primary paired fresh endpoint interception probability; secondary prevention and loss of previously discovered contacts, per-phase approach, KL/clip fraction and step norm. Require positive paired I difference in all three with mean ≥3 pp and no mean prevention loss to support a useful retention benefit. Otherwise report failure, including no first passages right-censored at budget. One CPU ≤90 min. No factor selection after observing results. |

The proposed D range changes the source of training IDs for **both** arms and requires an approved research harness with equivalent parity/physical draws; direct comparison to the original historical percentages would have a different population. The three paired seeds still do not establish broad generality. Exact total D1/D2 learning caps inherited from the earlier register remain proposals. A crossed initialization/stream factorial or replay intervention needs its own estimand and budget. An attacker steering seam, reactive release, cautious comparator validation or Mohzak's 6,000/12,000 budgets require separate decisions outside this central Gate A.

## K. Presentation implications

| Use | Evidence and language |
|---|---|
| Primary · M3 | Show all three SAC development curves and PPO curves with the same axes; annotate initialization, 20,480 and fixed endpoint. Label 100 reused development IDs. Use the final prevention figure for the held-out comparison. “Rush led both banks. One SAC seed acquired frequent pre-release interception.” [Existing curves](../m3_official/learning_curves.pdf) · [Final comparison](../m3_final/final_prevention.pdf) |
| Primary · M4 | Use paired seed points and separate interception/save bars. “IQL minus BC was −8.8, +4.2 and −3.4 IID points. Both means were below the expected demonstrator mixture.” Label N, mixture weights and fit budget. [Prevention](../m4_final/prevention.png) · [Outcome counts](../m4_final/outcomes.png) |
| Primary · external validity | Show the small eligibility funnel and existing reach sensitivity; identify the engineered radius and shot-conditioned sample. Credit StatsBomb and Metrica with appropriate source attribution. [Calibration notebook](../../notebooks/05_data_calibration.ipynb) |
| Backup/Q&A | Display the historical PPO first-interception table, exact CPU/Adam counts, seed-2 contradiction, paired-scenario interval conditioning and A34 evidence. For a pursuit illustration use labeled historical A2/B1 trajectories; a schematic is an analytical illustration. |
| Qualified interpretation | Common-reset action conflicts, group ESS and different flight errors make imitation ambiguity/phase imbalance plausible. Pre-shot contact avoids exposure to adaptive aim. The central reach calculation is an example with specified assumptions. |
| Exploratory only | Temperature caused collapse, replay primacy made seed 1 special, λ caused PPO failure, out-of-range Q caused IQL's outcomes, deception punishes rush. No direct intervention established any of these. |
| Exclude as findings | “PPO cannot intercept,” “RL beat rush,” “adaptive aim caused pre-release interception differences,” “ESS proves identical policies,” “the clipping bug caused collapse,” “IQL and BC are equivalent,” “our physical parameters are fitted to all real 1v1s.” |

December 7, 3 PM Chicago: 10 minutes plus 5 minutes of questions, all four teammates participating. One practical division is task/calibration, online learning, opponent shift and offline results. The existing official figures suffice. A27 and A28 stay essential for slide ownership, editable plots, attribution, an independent denominator check and rehearsal. No slide-deck work is included here.

## L. Decision and limits

**CONDITIONAL GO for B1; defer B2 unless separately selected.** Coordinator 03 should independently challenge the temperature-loss inversion, original-package dependency, train-only row contract, gradient comparison and treatment of paired uncertainty. The owner then needs to approve the exact B1 checkpoints, row set, forward/gradient operations, outputs and CPU caps in §I. No later-gate inference, training, collection, simulator work or change to scientific or governance files occurred in Gate A. Mohzak's design and teammate acceptance remain independent. The established answer is bounded by the accepted task, seeds, observed trajectories and available data. Endpoint diagnostics cannot recover unobserved training gradients or a counterfactual optimizer history.

## Appendix 1 · Historical run and behavior evidence

All counts and curves are from the archived ledger/manifest joins described in §C. For provisional runs use `results/m2_readiness.json` and `m2_episodes.csv`; for repeat/extended controls use `m2_diagnostic_runs.json` and `m2_diagnostic_episodes.csv.gz`. For sandbox run ID X, the pair is `results/m2_{action,optimization,reward}_sandbox/X.json` and `X-episodes.csv.gz`. An em dash in the first-passage column means censored at that run's budget. A zero is an observed count. No stochastic replicate or additional scenario was generated.

| Historical run / manifest ID | Transitions | Train I | First completed transition | End dev S | End dev I | End dev % |
|---|---|---|---|---|---|---|
| m2-provisional-v1-ppo-smoke-s17 | 4096 | 0 | — | 22 | 0 | 22 |
| m2-provisional-v1-sac-smoke-s17 | 4096 | 0 | — | 31 | 0 | 31 |
| m2-provisional-v1-ppo-pilot-s17 | 20480 | 0 | — | 22 | 0 | 22 |
| m2-provisional-v1-sac-pilot-s17 | 20480 | 0 | — | 1 | 0 | 1 |
| m2-learning-diagnostic-v1-ppo-repeat-s23 | 20480 | 0 | — | 27 | 0 | 27 |
| m2-learning-diagnostic-v1-sac-repeat-s23 | 20480 | 0 | — | 31 | 0 | 31 |
| m2-learning-diagnostic-v1-ppo-repeat-s41 | 20480 | 0 | — | 40 | 0 | 40 |
| m2-learning-diagnostic-v1-sac-repeat-s41 | 20480 | 0 | — | 18 | 0 | 18 |
| m2-learning-diagnostic-v1-ppo-extended-s17 | 102400 | 0 | — | 1 | 0 | 1 |
| m2-learning-diagnostic-v1-sac-extended-s17 | 102400 | 135 | 34835 | 52 | 18 | 70 |
| m2-action-v1-a0-distance-ppo-extended-s17 | 102400 | 0 | — | 28 | 0 | 28 |
| m2-action-v1-a0-distance-ppo-extended-s23 | 102400 | 0 | — | 26 | 0 | 26 |
| m2-action-v1-a1-distance-ppo-extended-s17 | 102400 | 0 | — | 20 | 0 | 20 |
| m2-action-v1-a1-distance-ppo-extended-s23 | 102400 | 0 | — | 30 | 0 | 30 |
| m2-action-v1-a1-sparse-ppo-extended-s17 | 102400 | 0 | — | 18 | 0 | 18 |
| m2-action-v1-a1-sparse-ppo-extended-s23 | 102400 | 14 | 23741 | 26 | 9 | 35 |
| m2-action-v1-a2-distance-ppo-extended-s17 | 102400 | 0 | — | 28 | 0 | 28 |
| m2-action-v1-a2-distance-ppo-extended-s23 | 102400 | 0 | — | 31 | 0 | 31 |
| m2-action-v1-a2-sparse-ppo-extended-s17 | 102400 | 0 | — | 34 | 0 | 34 |
| m2-action-v1-a2-sparse-ppo-extended-s23 | 102400 | 53 | 19913 | 10 | 4 | 14 |
| m2-action-v1-sac-distance-sac-extended-s17 | 102400 | 0 | — | 42 | 0 | 42 |
| m2-action-v1-sac-distance-sac-extended-s23 | 102400 | 0 | — | 46 | 0 | 46 |
| m2-optimization-v1-b1-ppo-extended-s17 | 102400 | 0 | — | 35 | 0 | 35 |
| m2-optimization-v1-b1-ppo-extended-s23 | 102400 | 44 | 25113 | 38 | 11 | 49 |
| m2-optimization-v1-b2-ppo-extended-s17 | 102400 | 5 | 93263 | 22 | 2 | 24 |
| m2-optimization-v1-b2-ppo-extended-s23 | 102400 | 15 | 25097 | 27 | 1 | 28 |
| m2-optimization-v1-b3-ppo-extended-s17 | 102400 | 0 | — | 39 | 0 | 39 |
| m2-optimization-v1-b3-ppo-extended-s23 | 102400 | 0 | — | 45 | 0 | 45 |
| m2-optimization-v1-b4-ppo-extended-s17 | 102400 | 0 | — | 46 | 0 | 46 |
| m2-optimization-v1-b4-ppo-extended-s23 | 102400 | 7 | 85794 | 22 | 4 | 26 |
| m2-distance-shaping-v1-ppo-extended-s23 | 102400 | 23 | 40128 | 15 | 6 | 21 |
| m2-distance-shaping-v1-sac-extended-s23 | 102400 | 0 | — | 48 | 0 | 48 |
| m2-sparse-replication-v1-ppo-extended-s23 | 102400 | 13 | 37929 | 4 | 0 | 4 |
| m2-sparse-replication-v1-sac-extended-s23 | 102400 | 153 | 33658 | 55 | 19 | 74 |

<details><summary>Every historical development curve, including unsuccessful runs</summary>

| Historical run | Dev prevention % in recorded order | Interaction grid from 0 |
|---|---|---|
| m2-provisional-v1-ppo-smoke-s17 | 36, 22 | 0, 4096 |
| m2-provisional-v1-sac-smoke-s17 | 34, 31 | 0, 4096 |
| m2-provisional-v1-ppo-pilot-s17 | 36, 22, 2, 7, 21, 22 | 4096 spacing to 20480 |
| m2-provisional-v1-sac-pilot-s17 | 34, 31, 18, 12, 21, 1 | 4096 spacing to 20480 |
| m2-learning-diagnostic-v1-ppo-repeat-s23 | 34, 39, 29, 29, 22, 27 | 4096 spacing to 20480 |
| m2-learning-diagnostic-v1-sac-repeat-s23 | 32, 36, 22, 15, 4, 31 | 4096 spacing to 20480 |
| m2-learning-diagnostic-v1-ppo-repeat-s41 | 34, 28, 39, 34, 41, 40 | 4096 spacing to 20480 |
| m2-learning-diagnostic-v1-sac-repeat-s41 | 20, 31, 31, 11, 7, 18 | 4096 spacing to 20480 |
| m2-learning-diagnostic-v1-ppo-extended-s17 | 36, 22, 2, 7, 21, 22, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1 | 4096 spacing to 102400 |
| m2-learning-diagnostic-v1-sac-extended-s17 | 34, 31, 18, 12, 21, 1, 24, 21, 26, 25, 24, 35, 27, 48, 47, 49, 57, 56, 54, 64, 71, 62, 63, 70, 67, 70 | 4096 spacing to 102400 |
| m2-action-v1-a0-distance-ppo-extended-s17 | 36, 30, 6, 28, 33, 10, 12, 31, 35, 31, 27, 27, 18, 28, 22, 30, 34, 19, 27, 35, 30, 26, 31, 26, 33, 28 | 4096 spacing to 102400 |
| m2-action-v1-a0-distance-ppo-extended-s23 | 34, 29, 25, 27, 28, 28, 22, 30, 28, 30, 24, 28, 31, 31, 25, 26, 20, 30, 18, 30, 25, 22, 30, 27, 27, 26 | 4096 spacing to 102400 |
| m2-action-v1-a1-distance-ppo-extended-s17 | 36, 31, 5, 32, 32, 9, 25, 28, 29, 22, 19, 34, 33, 27, 22, 31, 29, 31, 25, 18, 32, 30, 21, 33, 29, 20 | 4096 spacing to 102400 |
| m2-action-v1-a1-distance-ppo-extended-s23 | 34, 29, 28, 31, 18, 32, 21, 29, 31, 24, 28, 31, 34, 32, 27, 31, 19, 18, 32, 30, 31, 19, 30, 31, 32, 30 | 4096 spacing to 102400 |
| m2-action-v1-a1-sparse-ppo-extended-s17 | 36, 22, 3, 1, 19, 34, 1, 1, 2, 2, 8, 19, 6, 5, 12, 31, 13, 6, 18, 27, 14, 27, 20, 24, 19, 18 | 4096 spacing to 102400 |
| m2-action-v1-a1-sparse-ppo-extended-s23 | 34, 39, 23, 22, 28, 24, 14, 24, 16, 3, 13, 17, 17, 13, 17, 19, 20, 14, 24, 18, 7, 22, 23, 17, 24, 35 | 4096 spacing to 102400 |
| m2-action-v1-a2-distance-ppo-extended-s17 | 36, 31, 9, 29, 19, 10, 32, 29, 11, 34, 29, 26, 18, 30, 21, 32, 27, 24, 24, 29, 34, 29, 30, 29, 21, 28 | 4096 spacing to 102400 |
| m2-action-v1-a2-distance-ppo-extended-s23 | 34, 26, 26, 23, 21, 31, 29, 32, 27, 33, 22, 32, 8, 34, 30, 30, 26, 27, 31, 26, 31, 34, 12, 32, 33, 31 | 4096 spacing to 102400 |
| m2-action-v1-a2-sparse-ppo-extended-s17 | 36, 17, 13, 20, 25, 3, 1, 29, 30, 35, 32, 25, 20, 25, 30, 26, 5, 14, 28, 33, 30, 33, 31, 35, 31, 34 | 4096 spacing to 102400 |
| m2-action-v1-a2-sparse-ppo-extended-s23 | 34, 36, 31, 25, 22, 15, 15, 15, 13, 20, 13, 22, 20, 23, 21, 20, 16, 13, 20, 17, 23, 23, 26, 17, 20, 14 | 4096 spacing to 102400 |
| m2-action-v1-sac-distance-sac-extended-s17 | 34, 37, 23, 12, 25, 6, 21, 15, 25, 38, 37, 31, 24, 27, 26, 32, 29, 34, 31, 40, 29, 31, 34, 37, 45, 42 | 4096 spacing to 102400 |
| m2-action-v1-sac-distance-sac-extended-s23 | 32, 38, 24, 29, 12, 8, 18, 29, 31, 28, 43, 40, 44, 43, 35, 41, 35, 41, 46, 46, 42, 42, 42, 44, 48, 46 | 4096 spacing to 102400 |
| m2-optimization-v1-b1-ppo-extended-s17 | 36, 28, 35, 31, 29, 38, 39, 29, 33, 36, 34, 27, 28, 23, 27, 31, 33, 38, 38, 40, 36, 45, 44, 45, 46, 35 | 4096 spacing to 102400 |
| m2-optimization-v1-b1-ppo-extended-s23 | 34, 37, 36, 40, 43, 25, 16, 15, 22, 26, 26, 24, 28, 37, 31, 32, 27, 32, 53, 48, 61, 59, 55, 49, 38, 49 | 4096 spacing to 102400 |
| m2-optimization-v1-b2-ppo-extended-s17 | 36, 17, 15, 8, 32, 20, 6, 10, 37, 38, 8, 7, 21, 14, 15, 28, 38, 18, 23, 36, 25, 30, 15, 13, 17, 24 | 4096 spacing to 102400 |
| m2-optimization-v1-b2-ppo-extended-s23 | 34, 37, 37, 29, 25, 21, 14, 13, 18, 20, 12, 12, 12, 15, 15, 16, 22, 19, 24, 21, 15, 20, 20, 26, 14, 28 | 4096 spacing to 102400 |
| m2-optimization-v1-b3-ppo-extended-s17 | 36, 34, 36, 34, 33, 38, 36, 35, 37, 38, 37, 38, 38, 35, 36, 35, 37, 38, 39, 41, 44, 41, 41, 40, 37, 39 | 4096 spacing to 102400 |
| m2-optimization-v1-b3-ppo-extended-s23 | 36, 36, 38, 33, 33, 37, 37, 34, 37, 34, 36, 37, 36, 36, 37, 37, 37, 39, 40, 39, 38, 41, 40, 41, 45, 45 | 4096 spacing to 102400 |
| m2-optimization-v1-b4-ppo-extended-s17 | 36, 35, 28, 28, 24, 27, 24, 21, 21, 22, 24, 32, 34, 35, 38, 35, 31, 46, 38, 47, 44, 44, 49, 51, 40, 46 | 4096 spacing to 102400 |
| m2-optimization-v1-b4-ppo-extended-s23 | 34, 38, 34, 35, 27, 16, 22, 26, 23, 28, 34, 34, 34, 27, 30, 40, 38, 25, 16, 16, 14, 21, 28, 28, 24, 26 | 4096 spacing to 102400 |
| m2-distance-shaping-v1-ppo-extended-s23 | 34, 39, 42, 39, 15, 36, 1, 8, 18, 16, 14, 20, 18, 16, 16, 19, 20, 16, 19, 27, 14, 23, 23, 19, 22, 21 | 4096 spacing to 102400 |
| m2-distance-shaping-v1-sac-extended-s23 | 32, 36, 20, 32, 11, 15, 13, 11, 17, 17, 30, 32, 27, 40, 24, 33, 33, 27, 39, 34, 49, 40, 43, 47, 38, 48 | 4096 spacing to 102400 |
| m2-sparse-replication-v1-ppo-extended-s23 | 34, 39, 29, 29, 22, 27, 18, 17, 30, 24, 17, 21, 21, 24, 18, 21, 7, 4, 0, 4, 4, 4, 3, 6, 4, 4 | 4096 spacing to 102400 |
| m2-sparse-replication-v1-sac-extended-s23 | 32, 36, 22, 15, 4, 31, 22, 1, 18, 34, 66, 61, 60, 55, 51, 49, 61, 61, 64, 72, 64, 56, 59, 71, 65, 74 | 4096 spacing to 102400 |

</details>

<details><summary>Saved action profiles and movement evidence from both sandbox families</summary>

The sample clip and saturation fractions are from the archived common pre-release probe. The deterministic disk fraction, approach velocity and longest-trace summaries use recorded policy trajectories. Stochastic prevention pools archived draws. These denominators intentionally differ.

| Run | Det. pre approach m/s | Median longest approach s | Det. disk fraction | Probe Box clip | Probe saturation | Stoch. prevention |
|---|---|---|---|---|---|---|
| m2-learning-diagnostic-v1-ppo-extended-s17 | -1.108 | 0.0 | 1.0 | 0.996 | 0.996 | 0.01 |
| m2-sparse-replication-v1-ppo-extended-s23 | 1.512 | 1.05 | 1.0 | 1.0 | 1.0 | 0.05 |
| m2-learning-diagnostic-v1-sac-extended-s17 | 3.289 | 1.4 | 0.657 | 0.0 | 0.103 | 0.7 |
| m2-sparse-replication-v1-sac-extended-s23 | 3.266 | 1.45 | 0.479 | 0.0 | 0.057 | 0.7 |
| m2-action-v1-a0-distance-ppo-extended-s17 | -0.595 | 0.0 | 1.0 | 0.797 | 0.801 | 0.253 |
| m2-action-v1-a0-distance-ppo-extended-s23 | -0.636 | 0.0 | 1.0 | 0.76 | 0.764 | 0.263 |
| m2-action-v1-a1-distance-ppo-extended-s17 | -0.586 | 0.0 | 0.0 | 0.662 | 0.667 | 0.24 |
| m2-action-v1-a1-distance-ppo-extended-s23 | -0.649 | 0.0 | 0.0 | 0.529 | 0.535 | 0.29 |
| m2-action-v1-a1-sparse-ppo-extended-s17 | -0.614 | 0.0 | 0.0 | 0.536 | 0.543 | 0.227 |
| m2-action-v1-a1-sparse-ppo-extended-s23 | 3.433 | 1.45 | 0.218 | 0.641 | 0.647 | 0.367 |
| m2-action-v1-a2-distance-ppo-extended-s17 | -0.612 | 0.0 | 0.0 | 0.0 | 0.085 | 0.3 |
| m2-action-v1-a2-distance-ppo-extended-s23 | -0.671 | 0.0 | 0.0 | 0.0 | 0.109 | 0.283 |
| m2-action-v1-a2-sparse-ppo-extended-s17 | -0.206 | 0.0 | 0.0 | 0.0 | 0.014 | 0.3 |
| m2-action-v1-a2-sparse-ppo-extended-s23 | 3.04 | 1.45 | 0.995 | 0.0 | 0.939 | 0.203 |
| m2-action-v1-sac-distance-sac-extended-s17 | -0.54 | 0.0 | 0.5 | 0.0 | 0.078 | 0.39 |
| m2-action-v1-sac-distance-sac-extended-s23 | -0.599 | 0.0 | 0.334 | 0.0 | 0.058 | 0.45 |
| m2-optimization-v1-b1-ppo-extended-s17 | 0.976 | 0.175 | 0.0 | 0.0 | 0.006 | 0.307 |
| m2-optimization-v1-b1-ppo-extended-s23 | 3.189 | 1.45 | 0.213 | 0.0 | 0.053 | 0.433 |
| m2-optimization-v1-b2-ppo-extended-s17 | 2.841 | 1.45 | 0.0 | 0.0 | 0.044 | 0.283 |
| m2-optimization-v1-b2-ppo-extended-s23 | 2.602 | 1.45 | 0.0 | 0.0 | 0.034 | 0.307 |
| m2-optimization-v1-b3-ppo-extended-s17 | 0.864 | 0.0 | 0.0 | 0.0 | 0.009 | 0.32 |
| m2-optimization-v1-b3-ppo-extended-s23 | 0.665 | 0.0 | 0.0 | 0.0 | 0.009 | 0.31 |
| m2-optimization-v1-b4-ppo-extended-s17 | 2.132 | 1.45 | 0.0 | 0.513 | 0.52 | 0.377 |
| m2-optimization-v1-b4-ppo-extended-s23 | 2.848 | 1.45 | 0.0 | 0.565 | 0.571 | 0.373 |

</details>

## Appendix 2 · Official outcomes, logged losses and sensitivity

Each cell below is goals / saves / pre-release interceptions, followed by unconditional prevention. The two final ledgers contain 16,500 and 9,000 unique policy/ID pairs with 691,717 and 368,861 steps respectively. Every final episode resolved; no final miss or truncation. Deterministic/seeded benchmark policies appear once in the combined ledger.

| Policy | Direct (500) | Dribbling (500) | IID (1,000) | Adaptive (500) |
|---|---|---|---|---|
| angle | 227/273/0 (54.6%) | 230/270/0 (54.0%) | 457/543/0 (54.3%) | 496/4/0 (0.8%) |
| bc-s0 | 217/268/15 (56.6%) | 254/233/13 (49.2%) | 471/501/28 (52.9%) | 469/11/20 (6.2%) |
| bc-s1 | 146/315/39 (70.8%) | 190/279/31 (62.0%) | 336/594/70 (66.4%) | 403/45/52 (19.4%) |
| bc-s2 | 200/288/12 (60.0%) | 243/248/9 (51.4%) | 443/536/21 (55.7%) | 447/30/23 (10.6%) |
| greedy | 142/258/100 (71.6%) | 119/243/138 (76.2%) | 261/501/238 (73.9%) | 329/38/133 (34.2%) |
| iql-s0 | 289/209/2 (42.2%) | 270/230/0 (46.0%) | 559/439/2 (44.1%) | 498/1/1 (0.4%) |
| iql-s1 | 127/321/52 (74.6%) | 167/279/54 (66.6%) | 294/600/106 (70.6%) | 377/55/68 (24.6%) |
| iql-s2 | 222/246/32 (55.6%) | 255/229/16 (49.0%) | 477/475/48 (52.3%) | 446/16/38 (10.8%) |
| ppo-s0 | 318/182/0 (36.4%) | 307/193/0 (38.6%) | 625/375/0 (37.5%) | 500/0/0 (0.0%) |
| ppo-s1 | 346/154/0 (30.8%) | 333/167/0 (33.4%) | 679/321/0 (32.1%) | 500/0/0 (0.0%) |
| ppo-s2 | 342/158/0 (31.6%) | 329/171/0 (34.2%) | 671/329/0 (32.9%) | 500/0/0 (0.0%) |
| random | 362/138/0 (27.6%) | 365/135/0 (27.0%) | 727/273/0 (27.3%) | 500/0/0 (0.0%) |
| rush | 86/314/100 (82.8%) | 74/283/143 (85.2%) | 160/597/243 (84.0%) | 290/76/134 (42.0%) |
| sac-s0 | 300/200/0 (40.0%) | 290/210/0 (42.0%) | 590/410/0 (41.0%) | 500/0/0 (0.0%) |
| sac-s1 | 126/297/77 (74.8%) | 150/255/95 (70.0%) | 276/552/172 (72.4%) | 364/33/103 (27.2%) |
| sac-s2 | 265/224/11 (47.0%) | 268/222/10 (46.4%) | 533/446/21 (46.7%) | 480/8/12 (4.0%) |
| stationary | 381/119/0 (23.8%) | 373/127/0 (25.4%) | 754/246/0 (24.6%) | 500/0/0 (0.0%) |

<details><summary>External discount arithmetic and durations by outcome on IID</summary>

Means are over saved scenario rows for each policy. Discounted return is reconstructed as reward × .99^(episode steps−1). Differences among outcome-conditioned mean lengths mix different scenario difficulties.

| IID policy | Goal mean steps | Save mean steps | I mean steps | Mean external return | Mean discounted external return |
|---|---|---|---|---|---|
| angle | 45.66 | 39.02 | — | 0.086 | 0.079 |
| greedy | 37.89 | 32.3 | 43.37 | 0.478 | 0.341 |
| ppo-s0 | 43.03 | 42.38 | — | -0.25 | -0.164 |
| ppo-s1 | 43.65 | 42.91 | — | -0.358 | -0.233 |
| ppo-s2 | 43.59 | 42.51 | — | -0.342 | -0.222 |
| random | 44.38 | 43.14 | — | -0.454 | -0.294 |
| rush | 35.73 | 32.52 | 43.95 | 0.68 | 0.481 |
| sac-s0 | 44.77 | 43.16 | — | -0.18 | -0.113 |
| sac-s1 | 39.97 | 33.86 | 44.9 | 0.448 | 0.32 |
| sac-s2 | 44.35 | 40.9 | 50.95 | -0.066 | -0.034 |
| stationary | 44.32 | 43.54 | — | -0.508 | -0.33 |
| bc-s0 | 44.44 | 36.32 | 47.21 | 0.058 | 0.064 |
| bc-s1 | 43.66 | 35.38 | 45.09 | 0.328 | 0.247 |
| bc-s2 | 44.16 | 37.03 | 51.48 | 0.114 | 0.098 |
| iql-s0 | 45.57 | 37.96 | 40 | -0.118 | -0.054 |
| iql-s1 | 42.69 | 34.81 | 45.22 | 0.412 | 0.302 |
| iql-s2 | 44.6 | 36.21 | 44.31 | 0.046 | 0.056 |

</details>

<details><summary>Thirty SAC observations recovered from logged losses</summary>

The inferred H and current actor-action min-Q are last-update estimates as derived in §G. No empirical target-Q histogram, entropy time average or exact historical minibatch is claimed.

| Run | Transitions | Temperature steps | Logged α | Temperature loss | Inferred H | Inferred mean min-Qπ | Critic loss |
|---|---|---|---|---|---|---|---|
| sac-s0 | 20480 | 19968 | 0.0027055647 | -15.72393 | 0.6595 | -0.5950 | 0.00207 |
| sac-s0 | 40960 | 40448 | 0.00032522835 | 1.48187 | -2.1845 | -0.5473 | 0.07336 |
| sac-s0 | 61440 | 60928 | 0.00032066531 | -1.72592 | -1.7855 | -0.5499 | 0.00159 |
| sac-s0 | 81920 | 81408 | 0.0004539662 | 1.67751 | -2.2179 | -0.6084 | 0.00536 |
| sac-s0 | 102400 | 101888 | 0.00037579224 | 8.81068 | -3.1172 | -0.6586 | 0.08236 |
| sac-s0 | 122880 | 122368 | 0.00030895573 | 1.86593 | -2.2309 | -0.6424 | 0.06434 |
| sac-s0 | 143360 | 142848 | 0.00030640996 | -1.06680 | -1.8681 | -0.6097 | 0.00191 |
| sac-s0 | 163840 | 163328 | 0.00038421058 | 1.48157 | -2.1884 | -0.5309 | 0.01244 |
| sac-s0 | 184320 | 183808 | 0.00046498593 | 4.98236 | -2.6493 | -0.4685 | 0.01938 |
| sac-s0 | 204800 | 204288 | 0.0005896439 | -0.49585 | -1.9333 | -0.4405 | 0.02533 |
| sac-s1 | 20480 | 19968 | 0.00268306 | -15.00067 | 0.5336 | -0.4682 | 0.03457 |
| sac-s1 | 40960 | 40448 | 0.00033749675 | 2.26036 | -2.2828 | -0.4902 | 0.00199 |
| sac-s1 | 61440 | 60928 | 0.00092813116 | -2.66596 | -1.6182 | -0.4810 | 0.05031 |
| sac-s1 | 81920 | 81408 | 0.00091429491 | -1.83977 | -1.7371 | -0.3926 | 0.01848 |
| sac-s1 | 102400 | 101888 | 0.0011362324 | 0.56590 | -2.0835 | -0.4621 | 0.03358 |
| sac-s1 | 122880 | 122368 | 0.001349857 | 0.47836 | -2.0724 | -0.3605 | 0.02968 |
| sac-s1 | 143360 | 142848 | 0.0014985808 | -0.70537 | -1.8915 | -0.1965 | 0.03180 |
| sac-s1 | 163840 | 163328 | 0.0014997724 | 1.46816 | -2.2258 | -0.0812 | 0.02143 |
| sac-s1 | 184320 | 183808 | 0.0020984299 | -0.23382 | -1.9621 | -0.1989 | 0.02436 |
| sac-s1 | 204800 | 204288 | 0.0027920143 | -2.97286 | -1.4945 | -0.1059 | 0.01856 |
| sac-s2 | 20480 | 19968 | 0.0027171075 | -15.95298 | 0.7001 | -0.3926 | 0.00108 |
| sac-s2 | 40960 | 40448 | 0.00034392919 | 1.89259 | -2.2373 | -0.4812 | 0.02060 |
| sac-s2 | 61440 | 60928 | 0.00050595024 | 9.31163 | -3.2270 | -0.5949 | 0.00605 |
| sac-s2 | 81920 | 81408 | 0.00054000947 | 0.81326 | -2.1081 | -0.5077 | 0.02224 |
| sac-s2 | 102400 | 101888 | 0.00060372968 | -4.23769 | -1.4283 | -0.4319 | 0.10208 |
| sac-s2 | 122880 | 122368 | 0.00041552202 | 0.74601 | -2.0958 | -0.5046 | 0.01604 |
| sac-s2 | 143360 | 142848 | 0.00044092722 | -0.79049 | -1.8977 | -0.4888 | 0.03871 |
| sac-s2 | 163840 | 163328 | 0.00041174516 | -5.15637 | -1.3385 | -0.3960 | 0.04340 |
| sac-s2 | 184320 | 183808 | 0.000536924 | -5.13166 | -1.3185 | -0.5123 | 0.01967 |
| sac-s2 | 204800 | 204288 | 0.0003634009 | 1.30401 | -2.1646 | -0.3870 | 0.01393 |

</details>

<details><summary>Thirty PPO optimization readings</summary>

KL describes the last epoch, clip fraction the most recent optimization cycle and explained variance the most recent buffer/GAE return. Clip fraction concerns the PPO ratio. Reported entropy is the negative of the logged entropy loss.

| Run | Transitions | Approx KL | Clip fraction | EV | Submitted entropy |
|---|---|---|---|---|---|
| ppo-s0 | 20480 | 0.000303 | 0.0335 | -0.0251 | 1.3435 |
| ppo-s0 | 40960 | 0.00039 | 0.062 | 0.0347 | 1.3489 |
| ppo-s0 | 61440 | 0.00039 | 0.0524 | 0.0364 | 1.3427 |
| ppo-s0 | 81920 | 0.000263 | 0.0451 | 0.1246 | 1.3445 |
| ppo-s0 | 102400 | 0.000238 | 0.0418 | 0.1 | 1.3354 |
| ppo-s0 | 122880 | 0.000428 | 0.0832 | 0.2988 | 1.3258 |
| ppo-s0 | 143360 | 0.000917 | 0.1111 | 0.1363 | 1.3154 |
| ppo-s0 | 163840 | 0.000409 | 0.0655 | 0.109 | 1.3214 |
| ppo-s0 | 184320 | 0.000282 | 0.044 | 0.137 | 1.3068 |
| ppo-s0 | 204800 | 0.000395 | 0.0774 | 0.2258 | 1.2673 |
| ppo-s1 | 20480 | 0.000281 | 0.0312 | 0.1422 | 1.3394 |
| ppo-s1 | 40960 | 0.000447 | 0.0741 | 0.0739 | 1.3317 |
| ppo-s1 | 61440 | 0.000431 | 0.0767 | 0.1287 | 1.3306 |
| ppo-s1 | 81920 | 0.000312 | 0.0955 | 0.1048 | 1.3161 |
| ppo-s1 | 102400 | 0.000406 | 0.0637 | 0.0555 | 1.3238 |
| ppo-s1 | 122880 | 0.000279 | 0.0836 | 0.1773 | 1.3198 |
| ppo-s1 | 143360 | 0.00029 | 0.037 | 0.1397 | 1.3034 |
| ppo-s1 | 163840 | 0.000388 | 0.0668 | 0.2254 | 1.2933 |
| ppo-s1 | 184320 | 0.000503 | 0.0848 | 0.2462 | 1.3024 |
| ppo-s1 | 204800 | 0.000321 | 0.0575 | 0.2603 | 1.2957 |
| ppo-s2 | 20480 | 0.000424 | 0.0668 | 0.0164 | 1.3398 |
| ppo-s2 | 40960 | 0.000271 | 0.0244 | -0.0285 | 1.3358 |
| ppo-s2 | 61440 | 0.000281 | 0.0704 | 0.0859 | 1.315 |
| ppo-s2 | 81920 | 0.000206 | 0.0472 | 0.1149 | 1.3138 |
| ppo-s2 | 102400 | 0.000357 | 0.0657 | 0.0466 | 1.32 |
| ppo-s2 | 122880 | 0.000329 | 0.0765 | 0.1022 | 1.3242 |
| ppo-s2 | 143360 | 0.000485 | 0.0541 | 0.0785 | 1.3195 |
| ppo-s2 | 163840 | 0.000431 | 0.0747 | 0.0687 | 1.309 |
| ppo-s2 | 184320 | 0.000445 | 0.0724 | 0.0847 | 1.3032 |
| ppo-s2 | 204800 | 0.000479 | 0.0963 | 0.2215 | 1.2947 |

</details>

<details><summary>All endpoint IQL behavior and phase groups</summary>

Incoming phase 0 denotes possession, 1 flight. These are the recorded endpoint group statistics. No row-level bound-violation frequency can be inferred from one minimum.

| Run | Split | Behavior/phase | Rows | Median weight | ESS/N | Min target Q | Action RMSE |
|---|---|---|---|---|---|---|---|
| iql-s0 | train | angle/phase0 | 1638 | 0.989 | 0.995 | -0.141 | 0.203 |
| iql-s0 | train | angle/phase1 | 331 | 0.893 | 0.944 | -1.428 | 0.487 |
| iql-s0 | train | greedy/phase0 | 3133 | 1.017 | 0.999 | 0.016 | 0.087 |
| iql-s0 | train | greedy/phase1 | 350 | 0.873 | 0.953 | -1.359 | 0.291 |
| iql-s0 | train | random/phase0 | 1638 | 0.961 | 0.995 | -0.075 | 0.617 |
| iql-s0 | train | random/phase1 | 444 | 0.822 | 0.946 | -1.196 | 0.602 |
| iql-s0 | train | rush/phase0 | 1581 | 1.012 | 0.998 | -0.015 | 0.104 |
| iql-s0 | train | rush/phase1 | 130 | 0.883 | 0.87 | -1.458 | 0.445 |
| iql-s0 | validation | angle/phase0 | 363 | 0.993 | 0.993 | -0.094 | 0.222 |
| iql-s0 | validation | angle/phase1 | 90 | 0.875 | 0.956 | -1.243 | 0.507 |
| iql-s0 | validation | greedy/phase0 | 761 | 1.012 | 0.998 | 0.029 | 0.098 |
| iql-s0 | validation | greedy/phase1 | 98 | 0.839 | 0.935 | -1.236 | 0.302 |
| iql-s0 | validation | random/phase0 | 363 | 0.961 | 0.992 | -0.023 | 0.612 |
| iql-s0 | validation | random/phase1 | 112 | 0.85 | 0.908 | -0.916 | 0.605 |
| iql-s0 | validation | rush/phase0 | 354 | 1.03 | 0.996 | 0.045 | 0.134 |
| iql-s0 | validation | rush/phase1 | 47 | 0.788 | 0.805 | -1.202 | 0.498 |
| iql-s1 | train | angle/phase0 | 1638 | 0.944 | 0.996 | -0.199 | 0.274 |
| iql-s1 | train | angle/phase1 | 331 | 0.898 | 0.948 | -1.379 | 0.481 |
| iql-s1 | train | greedy/phase0 | 3133 | 0.959 | 0.999 | -0.033 | 0.117 |
| iql-s1 | train | greedy/phase1 | 350 | 0.853 | 0.947 | -1.177 | 0.331 |
| iql-s1 | train | random/phase0 | 1638 | 0.942 | 0.993 | -0.109 | 0.613 |
| iql-s1 | train | random/phase1 | 444 | 0.81 | 0.945 | -1.189 | 0.613 |
| iql-s1 | train | rush/phase0 | 1581 | 0.953 | 0.998 | -0.027 | 0.12 |
| iql-s1 | train | rush/phase1 | 130 | 0.846 | 0.888 | -1.319 | 0.48 |
| iql-s1 | validation | angle/phase0 | 363 | 0.946 | 0.991 | -0.122 | 0.297 |
| iql-s1 | validation | angle/phase1 | 90 | 0.929 | 0.94 | -1.23 | 0.511 |
| iql-s1 | validation | greedy/phase0 | 761 | 0.961 | 0.998 | -0.024 | 0.132 |
| iql-s1 | validation | greedy/phase1 | 98 | 0.827 | 0.933 | -1.097 | 0.376 |
| iql-s1 | validation | random/phase0 | 363 | 0.94 | 0.988 | -0.093 | 0.599 |
| iql-s1 | validation | random/phase1 | 112 | 0.853 | 0.873 | -1.026 | 0.625 |
| iql-s1 | validation | rush/phase0 | 354 | 0.954 | 0.997 | 0.047 | 0.148 |
| iql-s1 | validation | rush/phase1 | 47 | 0.786 | 0.888 | -1.218 | 0.523 |
| iql-s2 | train | angle/phase0 | 1638 | 0.985 | 0.997 | -0.19 | 0.214 |
| iql-s2 | train | angle/phase1 | 331 | 0.956 | 0.926 | -1.649 | 0.497 |
| iql-s2 | train | greedy/phase0 | 3133 | 1.003 | 0.999 | 0.09 | 0.086 |
| iql-s2 | train | greedy/phase1 | 350 | 0.915 | 0.95 | -1.327 | 0.315 |
| iql-s2 | train | random/phase0 | 1638 | 0.962 | 0.994 | 0.004 | 0.617 |
| iql-s2 | train | random/phase1 | 444 | 0.891 | 0.957 | -1.424 | 0.602 |
| iql-s2 | train | rush/phase0 | 1581 | 0.997 | 0.999 | 0.081 | 0.099 |
| iql-s2 | train | rush/phase1 | 130 | 0.914 | 0.884 | -1.524 | 0.443 |
| iql-s2 | validation | angle/phase0 | 363 | 0.983 | 0.995 | -0.08 | 0.235 |
| iql-s2 | validation | angle/phase1 | 90 | 0.971 | 0.944 | -1.387 | 0.52 |
| iql-s2 | validation | greedy/phase0 | 761 | 1.0 | 0.998 | 0.115 | 0.098 |
| iql-s2 | validation | greedy/phase1 | 98 | 0.837 | 0.935 | -1.266 | 0.359 |
| iql-s2 | validation | random/phase0 | 363 | 0.968 | 0.99 | -0.059 | 0.608 |
| iql-s2 | validation | random/phase1 | 112 | 0.947 | 0.863 | -1.02 | 0.613 |
| iql-s2 | validation | rush/phase0 | 354 | 1.0 | 0.997 | 0.162 | 0.125 |
| iql-s2 | validation | rush/phase1 | 47 | 0.835 | 0.803 | -1.305 | 0.508 |

</details>

<details><summary>All saved calibration sensitivity cells</summary>

Each of the 26 entries represents 100 historical encounters on paired development starts. Default includes the six benchmarks; alternative cases comprise five each.

| Keeper | Case | N | G | S | I | Prevention |
|---|---|---|---|---|---|---|
| stationary | recommended | 100 | 65 | 35 | 0 | 0.35 |
| greedy | recommended | 100 | 19 | 54 | 27 | 0.81 |
| rush | recommended | 100 | 25 | 47 | 28 | 0.75 |
| angle | recommended | 100 | 44 | 56 | 0 | 0.56 |
| empty goal | recommended | 100 | 100 | 0 | 0 | 0.0 |
| random | recommended | 100 | 71 | 29 | 0 | 0.29 |
| stationary | finer_dt | 100 | 64 | 36 | 0 | 0.36 |
| greedy | finer_dt | 100 | 17 | 57 | 26 | 0.83 |
| rush | finer_dt | 100 | 23 | 51 | 26 | 0.77 |
| angle | finer_dt | 100 | 42 | 58 | 0 | 0.58 |
| empty goal | finer_dt | 100 | 100 | 0 | 0 | 0.0 |
| stationary | coarser_dt | 100 | 65 | 35 | 0 | 0.35 |
| greedy | coarser_dt | 100 | 21 | 52 | 27 | 0.79 |
| rush | coarser_dt | 100 | 22 | 48 | 30 | 0.78 |
| angle | coarser_dt | 100 | 46 | 54 | 0 | 0.54 |
| empty goal | coarser_dt | 100 | 100 | 0 | 0 | 0.0 |
| stationary | smaller_reach | 100 | 70 | 30 | 0 | 0.3 |
| greedy | smaller_reach | 100 | 33 | 45 | 22 | 0.67 |
| rush | smaller_reach | 100 | 31 | 44 | 25 | 0.69 |
| angle | smaller_reach | 100 | 57 | 43 | 0 | 0.43 |
| empty goal | smaller_reach | 100 | 100 | 0 | 0 | 0.0 |
| stationary | larger_reach | 100 | 59 | 41 | 0 | 0.41 |
| greedy | larger_reach | 100 | 12 | 59 | 29 | 0.88 |
| rush | larger_reach | 100 | 15 | 56 | 29 | 0.85 |
| angle | larger_reach | 100 | 33 | 67 | 0 | 0.67 |
| empty goal | larger_reach | 100 | 100 | 0 | 0 | 0.0 |

</details>

## Appendix 3 · Reproducibility and detailed artifact receipts

The audit used Git object reads and tree diffs, byte-level ZIP/gzip reads, SHA-256, CSV groupings and NumPy array reads (pickle disabled). No project experiment entry point, test suite, notebook kernel, learner or simulator was executed. To reproduce the core Gate A checks, inspect the two Git trees with `git diff --name-status 27527610 1c82861d` and the design with `git diff --name-status 615b96c 1730636`. For A34 hash the outer bytes, index the nested ZIP by its basename, skip only the TSV's self row and verify every remaining member's length/digest. For the M2/3 curves group by run ID/bank/transitions, retain the final ongoing row only for interaction totals and compare to the corresponding manifest. For M4 reconstruct paired differences with fixed stratum weights (§G). The integrated saved verification scripts are source references; some generate files or instantiate learning components and were not invoked.

### Five checks a reviewer can reproduce from saved records

| Finding | Exact input and read-only calculation | Boundary of the claim |
|---|---|---|
| A34 | Read the root ZIP and the same-named member of the first backup as byte strings. In the nested archive, compare the name set to the 37 hash-bearing TSV rows plus the TSV itself. For each payload compare uncompressed length and SHA-256, including the empty verification and figure logs. Compare all payloads to the loose source and the retained restore ZIP. | One authenticated diagnostic package with redundant copies. The outer archive digest protects the inventory as well. |
| H1 | For each of [seed 0](../m3_official/sac-s0/run.json), [seed 1](../m3_official/sac-s1/run.json) and [seed 2](../m3_official/sac-s2/run.json), select the curve record with transitions=20480. Read diagnostics.ent_coef, diagnostics.ent_coef_loss and optimizer_steps.temperature. Seed 1 gives −15.000667572 / log(.002683060011) − 2 = .5336 nats. Use SB3 sac.py:227–249,295–302 and training.py:175–184 for logging time and reduction. | A single 64-row replay minibatch estimate for each seed. The optimizer counter and logged alpha refer to opposite sides of its last temperature update. |
| A08/A22 | Filter each paired [Sandbox A](../m2_action_sandbox) or [Sandbox B](../m2_optimization_sandbox) ledger by bank=train. Accumulate steps in recorded order and compare each cumulative count to transitions. Keep outcome=interception for the counts and first terminal transition; use the named manifest's first_training_interception as a separate check. | Retain ongoing tail in steps and omit it from resolved outcome counts. Saved endpoint approach profiles are needed for behavioral interpretation. |
| A33 | In transitions.npz select split=0 and step=0. Group by scenario_id; retain groups with all four behavior codes. Assert every obs in a group equals the greedy obs, order by behavior code, then calculate Euclidean distance between the *submitted* action pairs. For greedy/random the number of distances above .5 is 46; greedy/rush and greedy/angle each give 0, all out of 48. | The reset is shared by design. Later on-policy visits and the effect of hypothetical phase balancing cannot be inferred from these comparisons. |
| A18/H12 | Compare the 25 inventory entries beginning with the historical ZIP path to SHA-256 of each uncompressed ZIP member and its committed counterpart in results/m2_action_sandbox/. Inspect the clean integrated Git tree and collector lines 108–115 and 148–150. | The collection failure is implied by an absent required path. Replay of the collection is unnecessary. The three-way payload match and existing frozen checksums support the scope of the impact assessment. |

<details><summary>A34 · all 37 payloads</summary>

| Path inside the diagnostic ZIP | Bytes | SHA-256 |
|---|---|---|
| SUPERVISED_CAPACITY_DIAGNOSTIC_ONLY/SUPERVISED_CAPACITY_DIAGNOSTIC_ONLY-128x128-s17.pt | 78453 | 54f7974fcc8313496e07699e4632be1fefe0e4b7a8917a53a093ceb29fc43d59 |
| SUPERVISED_CAPACITY_DIAGNOSTIC_ONLY/SUPERVISED_CAPACITY_DIAGNOSTIC_ONLY-128x128-s23.pt | 78453 | 9c72c361088e7c3fad2eb9723895945f4bebe473fadee80333e9d637727bfdac |
| SUPERVISED_CAPACITY_DIAGNOSTIC_ONLY/SUPERVISED_CAPACITY_DIAGNOSTIC_ONLY-32x32-s17.pt | 10077 | 6ccf07f03bb67ac47ab4dfdacaee7a7d5ddda6975ad0da31ca87116db5eaa9d8 |
| SUPERVISED_CAPACITY_DIAGNOSTIC_ONLY/SUPERVISED_CAPACITY_DIAGNOSTIC_ONLY-32x32-s23.pt | 10077 | 6ca9fd25ded692caa0955163fa35277b0eecd8dd2f4d54231958050f821efd00 |
| SUPERVISED_CAPACITY_DIAGNOSTIC_ONLY/actor_probe.json | 435022 | 82f15ac914bf0a03b26a36482de5f30309928ddfc4c623d561968bd8e9a5748e |
| SUPERVISED_CAPACITY_DIAGNOSTIC_ONLY/dataset.npz | 360164 | 6efba95d9bbc31dbf2c680b948ea565dc00c752bf33a28d19406f1b2c533d41f |
| SUPERVISED_CAPACITY_DIAGNOSTIC_ONLY/dataset_manifest.json | 52391 | 3c95afa65d7e00db53bbf929aaf445a48f7b1abc2933ce6e85e46a6cb9b2e3e2 |
| SUPERVISED_CAPACITY_DIAGNOSTIC_ONLY/protocol.json | 535 | 09276c185fec1ec73f7927ef5fa1782b91caded75aad64741ccd666cd62722c0 |
| capacity_run.log | 148 | 83d5e611b2833279a39ef39670cca0372559d8d84caf87511f6cc2c73d6e1632 |
| checkpoint_initial_check.log | 439 | 186252c6edc55c3533c423ca0a83186d09a3cb1645a98acdff7a042cc495b4d8 |
| checkpoint_run.log | 172 | fd9184efe356c6b32fd82b289e7c6eafd01043da98a912d8b3c03b20c5a2f57f |
| checkpoint_verification.json | 1078506 | 8c89683e1182b27a038fd61b6b22a88b6ced56ac9ca38b4571d542da17f0d5b6 |
| commands.md | 1991 | e1d1a3694da57f972421ff6b8443777e7209dcb29cbf6fc85099dcc0cbe57a9c |
| figures/actor-fit-and-development.png | 178481 | 489d504058c8fd6c5638dd3fbcec73c96e7ff00e5f9ac8c3599c9506ae2a4a3a |
| figures/critic-and-rollout-advantages.png | 315884 | 98e23c4ea3b14be85a1e039ca382fdbbaf1c49852add92cf2fe622ff07e08674 |
| figures/lateral-reflection.png | 86364 | d0e40e088d72ac43f07bdd8f54ce09478c20beeb077e09f5a1dc5179b3eb6628 |
| figures/phase-gradient-stability.png | 263633 | 3b5836cfbc5dcbc7ea8684703407bda12a8aa4cb01aa235a1aa3d7f043e19b8e |
| figures_run.log | 0 | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| final_verification.json | 7791 | e7330f269749e699f6ae7600161a077ac53b71d07ceac67de2dc621e6323a42b |
| frozen_gae/a2-sparse-17-analysis.json | 1083148 | 0087220f8e032784fd1daaaf5d80c6198c523d4e1bd4aa3712aa81589158cf43 |
| frozen_gae/a2-sparse-17-frozen-experience.npz | 14484010 | ffb5fee0657f2aa03a949a8b6e14dbc87d25683fa4884901230ce7aa8ce70ab1 |
| frozen_gae/a2-sparse-23-analysis.json | 1078479 | edd4e5340e63096be763b12cd4dd074debadc7fd5d35d5b316c291d825cdce91 |
| frozen_gae/a2-sparse-23-frozen-experience.npz | 14339180 | e8116bcf855a0e1fa9902e5c4aca6a75757a66071e8da004f72d85d6276d3348 |
| frozen_gae/protocol.json | 9451 | b341f14b6ea0eedaea4765bfccc731dfe5d11c7137d68113e92f4f4716443a0f |
| frozen_gae/runtime.json | 584 | df2b5fc2ef61330f99aa3838a222938556de17223fb383f9ee94477599f6c3e7 |
| gae_run.log | 472 | beab8daa830146bd54fd97c0b26ad99c7792bce7621feec144edfd51a36bb6b3 |
| handoff.md | 16047 | d3fe6cfc927e6fe7a2efc5ebe83b6fa22f97cae3a217ec6c4ec092a964ae5fce |
| scripts/capacity.py | 12038 | 95bd31d7b10f81aefc5c83c7531f6039d72f829f0f246e3c4e45f7ed111c8770 |
| scripts/checkpoints.py | 8204 | 6417e1f22b3b2abb5dc589ca093f35cba163b45e6b5ea092fcde4a023732f471 |
| scripts/common.py | 6269 | fc9f35f79da4dc6a1dfd593056a573510a830501631d17422c4d0ad7a565c0d7 |
| scripts/figures.py | 8037 | cc3c60254a7c0c74858f1769587c3f007fb0190a95f644de586077afdf1f72e0 |
| scripts/gae.py | 26296 | 93342353ba7f73b68d93ccae267c777b52e3ef1aa546f9cabb97c90a053f943f |
| scripts/run.zsh | 501 | cb3e8d29ef7a2d3283e7072d8e72b0b2186e1b4d1e98b7498133cb3fba530aeb |
| scripts/verify.py | 5491 | b0e12e92a5311f15299f93a177ea77b92846c2733718481252c837312dcaeebb |
| tests.log | 5163 | bca8f15bcf3e959b8ad40c7a634e25b7d0ab91cbb100f1a8e6a36a0c1248f4cf |
| verification_initial.log | 0 | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| verification_run.log | 0 | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |

</details>

<details><summary>File-level evidence inventory · sizes and SHA-256</summary>

Paths starting `football-1v1-rl/` or `football-1v1-rl-m3/` are relative to the owner's project root; other paths are relative to the integrated checkout. The filename and containing directory identify run, method or experiment. This inventory covers published results, configs, notebooks and located local training/diagnostic packages. Hashes identify archive bytes; raw ledger hashes appear in run/evaluation manifests. Intact copies of original binaries stay in owner's storage.

| Evidence path | Bytes | SHA-256 |
|---|---|---|
| results/m1_episodes.csv | 83325 | 536a44ee39fe371befcfd6aa8ede9a369d7b26dcf992beaec3903c3cdd961a53 |
| results/m1_ppo_encounter.png | 21999 | de00e5f5baec242f55485d30916b3f4901f9adf74ab4830ead276c4333928606 |
| results/m1_ppo_replay.gif | 78048 | 403cddf10573c717c6d610e3e87e88a7997aacd5bd1fc294ca8e80e90d1716e9 |
| results/m1_smoke.json | 8993 | f5fc2d198a83af729d8eb0b99bc4a7c58db128e1267a15dc792ff981fa5bf6d1 |
| results/m2_action_sandbox/m2-action-v1-a0-distance-ppo-extended-s17-episodes.csv.gz | 117197 | 8a9b699e72ad2e77694699826dc9ff76d9906d5a29645fdad0df1f0adf1e1a2e |
| results/m2_action_sandbox/m2-action-v1-a0-distance-ppo-extended-s17.json | 39367 | 823766fa1170853e57f311d55e55b4abae62127d96d77487fd6af50145472022 |
| results/m2_action_sandbox/m2-action-v1-a0-distance-ppo-extended-s23-episodes.csv.gz | 117060 | bcc2d21844759173b43f0dc482adc08693236949ca4e0b1aaea99248a83155ec |
| results/m2_action_sandbox/m2-action-v1-a0-distance-ppo-extended-s23.json | 39327 | dec11945600c154e91b231528952fb5fc997726e1f2a5ac83631fe00cede2c1f |
| results/m2_action_sandbox/m2-action-v1-a1-distance-ppo-extended-s17-episodes.csv.gz | 117206 | 24c36bb5744558f90b97f360f5a95331bfa5e734d38ed528f577bf5472f8b904 |
| results/m2_action_sandbox/m2-action-v1-a1-distance-ppo-extended-s17.json | 39336 | ee9351809bda3b5dfd884ec31f3907dabff462406752895b9fef82a1fb18fa27 |
| results/m2_action_sandbox/m2-action-v1-a1-distance-ppo-extended-s23-episodes.csv.gz | 117164 | df4a2c1faf4ec5fe947675165b7eb96d80984adaf005fc7ff2b81d7e9ee8f680 |
| results/m2_action_sandbox/m2-action-v1-a1-distance-ppo-extended-s23.json | 39322 | 00438873ba6b9377187371878a0a43d1940bf1db0b372387ae8af9b793e03def |
| results/m2_action_sandbox/m2-action-v1-a1-sparse-ppo-extended-s17-episodes.csv.gz | 42312 | 8b09e3824e3a1807100d9307c6428af654bfe8013f6f67567f8fb2d1ba0b6863 |
| results/m2_action_sandbox/m2-action-v1-a1-sparse-ppo-extended-s17.json | 39208 | 96c89a4734f713fb3d39edc88ebb92276ad2e3c36ebd9c274aae257077dde9d5 |
| results/m2_action_sandbox/m2-action-v1-a1-sparse-ppo-extended-s23-episodes.csv.gz | 42870 | 3f9f0731a75d769336178b4107b1396ea4cc617a855c1769fcc608a7034b70d0 |
| results/m2_action_sandbox/m2-action-v1-a1-sparse-ppo-extended-s23.json | 40008 | a89d28bf3caa2e0f4c6928b5a0dea86421f66772f8ad4ba7a27e2e6ef6f89e06 |
| results/m2_action_sandbox/m2-action-v1-a2-distance-ppo-extended-s17-episodes.csv.gz | 117130 | 54a5884dcde8279b7023533401c77d3cedc8ced34cc0ac1562228f21fb7bb9b9 |
| results/m2_action_sandbox/m2-action-v1-a2-distance-ppo-extended-s17.json | 39013 | 6a3dbb65cbac0396af139c1d75ef991805119c473d39709f8f34049474392479 |
| results/m2_action_sandbox/m2-action-v1-a2-distance-ppo-extended-s23-episodes.csv.gz | 117063 | c54c535cb419d9da8c9b8e9e0ec0c74d683220e621b8949eeeec657dee38df66 |
| results/m2_action_sandbox/m2-action-v1-a2-distance-ppo-extended-s23.json | 39007 | c010c35cd7d046b32c7d75b18e7c35a28099c00f343b8082942e7fc77984be63 |
| results/m2_action_sandbox/m2-action-v1-a2-sparse-ppo-extended-s17-episodes.csv.gz | 42355 | cafc16916989b72a0fb034ce43a9ea81deb65253ec1273622a8d0d55c32b2061 |
| results/m2_action_sandbox/m2-action-v1-a2-sparse-ppo-extended-s17.json | 38924 | a994f292ad94c95fe57d05a02445ffd7fe6832ef2bd3297ae7c8e22d08f9388e |
| results/m2_action_sandbox/m2-action-v1-a2-sparse-ppo-extended-s23-episodes.csv.gz | 43202 | eb4b5f94058c2d9f013b4e0d6540e39db026b10941b82ad78f038a19362934b5 |
| results/m2_action_sandbox/m2-action-v1-a2-sparse-ppo-extended-s23.json | 39690 | a5df709c0e7f9f9b54cf5e087d42aa424c1272b8aced467954697fc99b68505e |
| results/m2_action_sandbox/m2-action-v1-sac-distance-sac-extended-s17-episodes.csv.gz | 117755 | 82ec5218e786a6c7e174808862667a6337f9f57bf01c1f6bf983146fd88394c4 |
| results/m2_action_sandbox/m2-action-v1-sac-distance-sac-extended-s17.json | 35150 | 3b603d0168eab114364c91edff897226dac668d4ea69035bdadc1b06c675244f |
| results/m2_action_sandbox/m2-action-v1-sac-distance-sac-extended-s23-episodes.csv.gz | 117363 | 7b6ce05424579e83e5393e5197fab742b7658b45e1a65cc926771c1b5ece0696 |
| results/m2_action_sandbox/m2-action-v1-sac-distance-sac-extended-s23.json | 35138 | 43a207129064418d4e20997a597369fbfabc19525af8b763e2c627b0a6edd471 |
| results/m2_action_sandbox/profiles.json.gz | 149592 | edf89c44346f6762bbcc379c86a4c0d057710ca615363d450b9714a2674afb44 |
| results/m2_data_calibration.json | 78956 | e80ca5a4a818144d7786c0770bd9a245f68d178be4d1f0b25ff333271743f1ce |
| results/m2_diagnostic_behavior.json | 72445 | 7dfca1b73c6bec6acaf5d2e8b704c0193297ecb0ce61dee43628e4219e1ed8b2 |
| results/m2_diagnostic_episodes.csv.gz | 109286 | 935b6d81d26dc5def4fe07083c3039190d952097085309f49fcb385db2da6782 |
| results/m2_diagnostic_runs.json | 174886 | 2f77e272e8594bd836c1e11470ced13856abdbe0185e8cd16ddf1e6e17572e04 |
| results/m2_episodes.csv | 491421 | a79fea512e81a694910134f0330c18b76e1b989d456aa1e4bd4e9ec2568d2c16 |
| results/m2_optimization_sandbox/m2-optimization-v1-b1-ppo-extended-s17-episodes.csv.gz | 43231 | 5f1ffa1c37ec0f05fe111421cff919953f830046076617299f7141c259bc3f27 |
| results/m2_optimization_sandbox/m2-optimization-v1-b1-ppo-extended-s17.json | 46288 | dfcbb24eb5435cecf221614691e7473540709c283bac18042692f3192deb9823 |
| results/m2_optimization_sandbox/m2-optimization-v1-b1-ppo-extended-s23-episodes.csv.gz | 43884 | 202e5a6b6360392123bd8e3ddf7d15732f0456d98b788a72852b98a62ed9697c |
| results/m2_optimization_sandbox/m2-optimization-v1-b1-ppo-extended-s23.json | 46909 | 30eaf39e151918b39971ef64df254a6fa26b5e8b98e7587495acdc107b6c30a0 |
| results/m2_optimization_sandbox/m2-optimization-v1-b2-ppo-extended-s17-episodes.csv.gz | 43104 | 9e9cfc8aaf0a41cbe796322f411631d2bc3ecea52b28d7e6a594fd4185cdb57d |
| results/m2_optimization_sandbox/m2-optimization-v1-b2-ppo-extended-s17.json | 325849 | 31eb1530634e6eb49f45c70af2819d2fb612b6ad3dcf898404c1eaa307723937 |
| results/m2_optimization_sandbox/m2-optimization-v1-b2-ppo-extended-s23-episodes.csv.gz | 43101 | 1fb23705aecc161aa18aed6896e5d6bc15164b9c0467b857beeb1a9572003b61 |
| results/m2_optimization_sandbox/m2-optimization-v1-b2-ppo-extended-s23.json | 326387 | f68e69f31acdb2e16d9bfe89bcb1dd3c9c5871e0a76f29ac617a18c315dc90ce |
| results/m2_optimization_sandbox/m2-optimization-v1-b3-ppo-extended-s17-episodes.csv.gz | 42725 | 99bd3752e05ac1daf409a1919dbc8ee2e81e3d53d18644fd4163892a6f330eb3 |
| results/m2_optimization_sandbox/m2-optimization-v1-b3-ppo-extended-s17.json | 58260 | 5837ef68abc9961454a5ad71869adb0577c7baf9965b75ee828f21e6f97f6c35 |
| results/m2_optimization_sandbox/m2-optimization-v1-b3-ppo-extended-s23-episodes.csv.gz | 42657 | d617750559af5467ba364f0becbb064e980fddae0038678f9da437a55705e3bc |
| results/m2_optimization_sandbox/m2-optimization-v1-b3-ppo-extended-s23.json | 58289 | 7b442d0594428beeb34b575781780b8ff70db98e0237ff7a20bf613db52bcae9 |
| results/m2_optimization_sandbox/m2-optimization-v1-b4-ppo-extended-s17-episodes.csv.gz | 43229 | 10b0839fafd769a5b9237818d89906c801b82bd282b13552d234823384bc3672 |
| results/m2_optimization_sandbox/m2-optimization-v1-b4-ppo-extended-s17.json | 46501 | 7aa182933b7852c18d4fd9695a840fb1d5efc48c8d1ddd585c952330e9144a89 |
| results/m2_optimization_sandbox/m2-optimization-v1-b4-ppo-extended-s23-episodes.csv.gz | 42846 | d0da03f51a38cc4d6f504ee8834964f3610c461cb245637f1c6c6bc094253aa0 |
| results/m2_optimization_sandbox/m2-optimization-v1-b4-ppo-extended-s23.json | 46768 | 92814e8fdb5916d72f3c7f87d4e6bc66077562d4b94df31e2779c44ed041cbfa |
| results/m2_optimization_sandbox/profiles.json.gz | 80386 | 1d02afe0b74b71fb466ffce819fb42a09a214ebb943694a99c6d78de5b472ff9 |
| results/m2_readiness.json | 37193 | aa6bcf3fc971fb2b8dc2dd674d77a9de0aab3ec9b23321eed8112173f0ca3eca |
| results/m2_reward_sandbox/m2-distance-shaping-v1-ppo-extended-s23-episodes.csv.gz | 136069 | d608fe2edc6b78d3fbaf0f4af7dd11e2cffb6ad6940c513233df36901b81bfa7 |
| results/m2_reward_sandbox/m2-distance-shaping-v1-ppo-extended-s23.json | 98995 | 9d3e0bdd28fedf236216673e371beb8e407c5db9a2fcdfb853fc86ed49d28e3f |
| results/m2_reward_sandbox/m2-distance-shaping-v1-sac-extended-s23-episodes.csv.gz | 135012 | f62b5fc3e476d92d65906c6f5b629ba29efe8e6f19e747c575bd6253cb22e365 |
| results/m2_reward_sandbox/m2-distance-shaping-v1-sac-extended-s23.json | 95820 | 7c28837e4fba9408cd44f4f0067f1bc7577de8a29b910a75beae776ac5b729ca |
| results/m2_reward_sandbox/m2-sparse-replication-v1-ppo-extended-s23-episodes.csv.gz | 41993 | 1785ecda81261a8447c649cbd53ddcf8b240a82947b276fc0be710b4614f0df3 |
| results/m2_reward_sandbox/m2-sparse-replication-v1-ppo-extended-s23.json | 97395 | 37c643b8a1d775eb448eaa4b7e65370ced5935f69a9f6cefefc8feb60321d8b9 |
| results/m2_reward_sandbox/m2-sparse-replication-v1-sac-extended-s23-episodes.csv.gz | 45056 | ef18e6fee3d4be71a2f3c56820749e1921b432be8f572262a48d220a788a82e7 |
| results/m2_reward_sandbox/m2-sparse-replication-v1-sac-extended-s23.json | 95245 | fc9b4ed8e57a4f4edc9e21e8461838c04d219b663dd2d7bef626db2c89516611 |
| results/m3_final/episodes.csv.gz | 692029 | 0d0872aae1917976ee6b6129532821521d7fde8d95a5c1ea84dac951f4f7ed49 |
| results/m3_final/evaluation.json | 14179 | a7e9c1a56650dd3da3f93c8c8afdf57ee3569e33ce15496d4cc01b3943df9a4a |
| results/m3_final/final_prevention.pdf | 16309 | 59434e24698d511ad1703b24104018bc8120d371afb78b18278c557edb586f13 |
| results/m3_final/outcome_comparison.pdf | 16066 | 439b5a1a36cbf9ceef9b700ea7fc5a917fb1b07c8cc7a16b9cbab27f334b9812 |
| results/m3_final/paired_scenarios.csv | 8913 | b74639fd447e3e3de56e1db5849a57e3dba62cd7577c9b830243ceb208853aba |
| results/m3_final/paired_seeds.csv | 243 | ec8b64372fddebe38bb331219d7d65f873d0da702cf2b4d99545461f94bea714 |
| results/m3_final/policy_outcomes.csv | 2782 | 59874cc9a25197010e2f22a47dd65d81dd35d4c61552ab34291405b30a6fdd70 |
| results/m3_final/prevention.csv | 445 | b1559c3dac0e747449cc3da7602a4a259db61eb5a5c2104606cee619cec15c4e |
| results/m3_final/seed_outcomes.csv | 1634 | 7b1fddccaa5a8e0d7b162c1cd30d31161273be230546ea056960a69c52877240 |
| results/m3_final/seed_summary.csv | 501 | 517c70a7782a7d395293fdfdac7dd39db7c6da66e55d526fa33257e3671cf9a6 |
| results/m3_final/verification.md | 6828 | ea0a1010f0ea59c7a549bba7c7835dbb12277319375fe14abc051e3a3aeb1ec3 |
| results/m3_final/verify.py | 7327 | 5c142c342b478848488d5c9467cae27aee6eff77e3aca90cc2a8c0f60e9161f7 |
| results/m3_official/configuration.json | 3978 | ad054ab63c9de8fc16b48281a61e4786447e6248c821c9b41655764d706d6644 |
| results/m3_official/curves.csv | 11299 | 8c627736dc173b1c85f1cf5d302779155cbebbc3cdbe532eca8804a5796f5b1a |
| results/m3_official/curves_mean_sd.csv | 13006 | 0df8a4194cdf60829add3787a2785ed77efbbd5ce824852e42ddae9a07dd0d36 |
| results/m3_official/endpoint_comparison.pdf | 17622 | 97b2bb22c391069f4eef3cdbd12dbf7ce6248132e175cc58e313325d7fd19963 |
| results/m3_official/endpoints.csv | 1396 | b29f44bbd42ecf883f6d5d10e60f65ec4e1fa413789b1ad04fef68a2ec205eb9 |
| results/m3_official/historical_heuristics.csv | 956 | fb4a1f03db5afe0b588589bfd522239808d160c1efec2954f8e5c2cec65c4a9e |
| results/m3_official/learning_curves.pdf | 15891 | 7e606b1ed2440dc4d866c57b5ede16d5cc9159461be89ea401228aaef8837ccd |
| results/m3_official/paired_sac_minus_ppo.csv | 783 | d79799abd2b70b9e3e400e66acd167dfa69ce859ecdc7719d168917bf50947bf |
| results/m3_official/ppo-s0/episodes.csv.gz | 87394 | 61bad5e6c0127a72523ef78102d41ea649297eef723b319e71a61db7f4f5a474 |
| results/m3_official/ppo-s0/run.json | 28126 | 40016cbde8dea5df6d50d41c830f289df187e2f9b01dd4c6b533b4ff3c47dcc1 |
| results/m3_official/ppo-s1/episodes.csv.gz | 86289 | 50acecd37a95bc30fbb52e1c9cdeb9b2857b391a13a26c0aefe318475cda2471 |
| results/m3_official/ppo-s1/run.json | 28144 | c974cb20e3ccc4b3c9d38c9c64165295edee84f378b6ae64da27a76c65e519c2 |
| results/m3_official/ppo-s2/episodes.csv.gz | 87285 | 19d5c476d74a3d28cf2975b03b60583d2654fa3f740ffe98b4f07e41cef39f2c |
| results/m3_official/ppo-s2/run.json | 28129 | 57a929c1c6571cc44082a31d73ea9632d4b6df09f8b6176dc073cb384758c255 |
| results/m3_official/provenance.json | 2745 | b54817dfe42bfa4d1870d2061760d50bff58cb6e2de76b0b8cf49e6e79a0e7d9 |
| results/m3_official/runs.csv | 1679 | 4e782b9d9f14e3b2ca2f170caefd059b4741879133743fbe49d46a5940388bd7 |
| results/m3_official/sac-s0/episodes.csv.gz | 89735 | cec61330da842e666667b913c3168ff38f8e8968912965654c3a1eaf8eb61c77 |
| results/m3_official/sac-s0/run.json | 26467 | 53b8110d0cb34109bcb2c6dee9f66cecdae11dbf52a27084eab87f3af29bd96a |
| results/m3_official/sac-s1/episodes.csv.gz | 98486 | 0f4ed96c8247ce457de9b3d67a56afc345bde3404c8f98df96607322552d49e7 |
| results/m3_official/sac-s1/run.json | 26761 | c332afa2bc4960d9dd87855337468567ec74fed331c05ba021b42b2360dafd30 |
| results/m3_official/sac-s2/episodes.csv.gz | 91636 | 8b998e1768476a4cc7d3e252c09e1ecb10cc2e76f399936095e547cb62a73646 |
| results/m3_official/sac-s2/run.json | 26470 | c507591f4315f827c8a94e37db17021e2520df2f59b378a59736c24fc3ae261e |
| results/m3_official/sac_s1_interceptions.csv | 3322 | 6ef76ab974b05c8800977904da0044b5caa0c0c41f91c44770b5232d77dcb4d2 |
| results/m3_official/set.json | 3180 | 26a0eca2aed8835b25ed8221d8b001e2983af5c2217872890153b092b920f09a |
| results/m3_official/verification.md | 7766 | dfc64b581963649801a513c43af940b1364ca049b465307762b25f4753839143 |
| results/m3_official/verify.py | 10965 | 7f1783aedbc39886e2df57dabcffc677d1a459f547a68e14cb61d54a85c070d8 |
| results/m3_preflight/manifest.json | 38019 | 3815df5348b9c9ccb533692b60336f379d5b6dc40e6824558586cf8d9ce8a45b |
| results/m3_preflight/ppo-s907-episodes.csv.gz | 11766 | 3281a331c605c68a343976cce3956033489697987299f2acb5a283e06b0a2186 |
| results/m3_preflight/sac-s907-episodes.csv.gz | 12614 | 10694b232bd9c5ee648f6dead629d3e251098325c07a5f431c4d97b71752b354 |
| results/m4_dataset/completed.jsonl | 29088 | 2433a8c9a207cd70ded43d41f6b30bb39bb60fdf3b00b03fa8314d85edd20ae5 |
| results/m4_dataset/coverage.csv | 11562 | 99829a3b3f063dff2a57c42cb13d3dc9ecf62b2042e6c7fc2ee1570f202b393a |
| results/m4_dataset/episodes.json | 57256 | 89c2ec0d3f9b54060e3c22208ef1b0f5f79f4bd3cb84e7fc7877b63ff9a5469a |
| results/m4_dataset/files.json | 1115 | 43dd9e7db650ad95949cc7d71df5280e3f177c2dd096b06ab6eba8ee06306dff |
| results/m4_dataset/inventory.json | 366376 | 7cfe187885ef92feff4e0db0d2cc66febfd2b913aa65cb09696e60c15c84ea9d |
| results/m4_dataset/manifest.json | 26014 | 1486614c9bbe60b0105bcad2685a08fe27615c43ba9ae6ca0fc450ac3128b77b |
| results/m4_dataset/observe.py | 2824 | 3c69e2408ae2c77edce9e943418e124112aab575e4f31d40e38adcd4e72e9b79 |
| results/m4_dataset/partition.json | 3592 | 2583b255789e6616453c95086108a550788e6f465d609abff469b33fc80b81a8 |
| results/m4_dataset/plan.json | 13177 | eaaa2c24599b89aff26d3e96f74c9f54517858761675c52c0c2e4aeabacda096 |
| results/m4_dataset/transitions.npz | 634162 | 9cc8b63ce4f3c3d18c28657a900903686f75482de556b328b7c732816217eae2 |
| results/m4_dataset/verification.md | 8381 | 0aa2647e0b13f467258dfef7d8f41915de91126ced4d28e63044104bf24ac93e |
| results/m4_dataset/verify.py | 7313 | a09114cdf623251b4b605ccaac9254502fe4ffab7b43c5ac38bcd2bd74857fb9 |
| results/m4_dataset/witness.json | 760 | eab5ce591f57f8ad46b5d0df2bf0ced0458f8e7aef3ba9dae50d95fdc79ca73f |
| results/m4_final/episodes.csv.gz | 384240 | c80596b67988cb9b39bd4f09ba9078b446a8d212e4ff3c8bd717769cb093c27f |
| results/m4_final/evaluate.py | 7032 | bf7ee4f47b7c6c4228623ad9ad79240465f2b35a57d2555274beabdb5a1b8282 |
| results/m4_final/evaluation.json | 10804 | e96dc289d50ba612397c0bf33f818d16a35a57d4bc415d914b1cfd02996a2e00 |
| results/m4_final/gaps.csv | 280 | 938dc438497372eb928fdefaab0d6a0d5f9526feaf28e14561dde07d6cd08f0d |
| results/m4_final/mixture.csv | 99 | 72ad6cc3413c3fe531558430d1b8f2d5a286094d9eed783c1023ff816d9cd850 |
| results/m4_final/outcomes.csv | 5508 | 0dc6629e0b547858d72c7785c01ed55ba6401219058f61f948fe7ff868813eaa |
| results/m4_final/outcomes.png | 36808 | 516b679b4190b86f2209305c0fb40972f93f30264b6066e64b6b3d16de9fec6f |
| results/m4_final/paired.csv | 14605 | 8d64634c723385f869c73b95c6a8734253b6d58c80441edb040af43b28a53514 |
| results/m4_final/prevention.png | 43453 | 24d077ad084a469a9fe4eae283d5d2c9dd851ebdd8e2806b5288d7d9fe8155c6 |
| results/m4_final/seed_summary.csv | 2059 | 20e00148a248974d2d9cc536a8de0e0ddeb87f7e90ea8529f19fe515207ac66f |
| results/m4_final/test_static.py | 1391 | 7934fd1646a232014dbd2f8599197826488c06cf16f97c8817da12eb61a56ded |
| results/m4_final/verification.md | 6877 | 1d8998f10520875a9037f20104c1999b3694510ab5c3d508bc8265e8139bdfd9 |
| results/m4_final/verify.py | 7696 | 581c246e571b663a50ad42dcb77889ed932bf5bfa1d0fad8b60bbf5757f04883 |
| results/m4_fits/bc-s0/checkpoint.pt | 28047 | 4d74d85b15f886f6e480cda068697109adf0a47e32753be16b57a7c3a0fa9fd5 |
| results/m4_fits/bc-s0/diagnostics.json | 52528 | 303be199f73d5bc9475eafc16d3f0395717924d63d23620158bab05a2800ffaa |
| results/m4_fits/bc-s0/isolation.json | 1029 | 6d696b9841a89a2f6c53cc36eeb8b207609b0905aef46c962ed234aede81da7c |
| results/m4_fits/bc-s0/run.json | 1484 | 94f01f8977d2f1ab3c51bcae90b185d2e50a34a06d780b30fc4406a601dd772b |
| results/m4_fits/bc-s1/checkpoint.pt | 28047 | c1d492c6ad6d9512c9eb3fc2922d909fd2d8107e977ce8f3ac48fe3e0f061e4e |
| results/m4_fits/bc-s1/diagnostics.json | 52493 | 6cbbd9c3d283729029fcbe0a4bab82a2940f02cc52c91fcf292588b1e5d9c5a7 |
| results/m4_fits/bc-s1/isolation.json | 1028 | 0729919151525edd925f8b43a9f7c9e19e4465054d7bfc9d60e21e6b17696569 |
| results/m4_fits/bc-s1/run.json | 1485 | 1470ef5c332afa2f333bf2362626716efee3230326e579d84735eb5cea7bab06 |
| results/m4_fits/bc-s2/checkpoint.pt | 28047 | 464050303a9789231554492e1e25506fd199bbe049f3d5d69b65956816903882 |
| results/m4_fits/bc-s2/diagnostics.json | 52571 | 63a0f02327e030afef7b26eddd454eaf464c3625b284d6f4455a683e830e26c4 |
| results/m4_fits/bc-s2/isolation.json | 1028 | c00039f8678d1f070c84fb139d70346866338a6bc73aeae6a40ee91d287d0976 |
| results/m4_fits/bc-s2/run.json | 1484 | c39bf2dd78d2dbf9a10dbd6ef97b15fed4521d997e22541e6a7da1007acbf846 |
| results/m4_fits/diagnostics.csv | 388261 | 6f018be65d0bef6fa4b9e3162eefe03e4162dedfba4a0acd35e07d8fd1d36de3 |
| results/m4_fits/execute.py | 2899 | 61967348ced62eed999e04e4fddd59bee6b892fa64ebd69eeffaa2e0c4cd960d |
| results/m4_fits/iql-s0/checkpoint.pt | 284639 | 0a87ce62d523b7c83599e2a8958d793ea8d19f9371aaa36a8048a097f5b0603c |
| results/m4_fits/iql-s0/diagnostics.json | 207538 | c488e80545e16c3315cf4dc1bdf569cf90a0e00c72209763b18e0a11d0dce2bb |
| results/m4_fits/iql-s0/isolation.json | 1030 | 29f59b5859be4b93f835eaacbfb90f1e29fbfe847f685e329a216ad8b07af2c0 |
| results/m4_fits/iql-s0/run.json | 1534 | 17c233d388905f20245ecdb3bec41028beddb775aad9e86a3de114e228afca91 |
| results/m4_fits/iql-s1/checkpoint.pt | 284639 | 6f562ff5668feeb57f44d9091307e623fdad44cb3441182cda6693dce1d975aa |
| results/m4_fits/iql-s1/diagnostics.json | 207423 | 4127b093eb0ad6692a2519e8f4759b52b5f6d2d2ee5c9013fdcb7fbfbc6ee452 |
| results/m4_fits/iql-s1/isolation.json | 1030 | 7b8ff36b56d6b5fccfde149dbf87db7cd93616d491b0b2bdb6dd3343b117d61d |
| results/m4_fits/iql-s1/run.json | 1532 | 699123b963607e360af9717e72103cb18af30ee3a1bccd1de9b960d982a1d8a9 |
| results/m4_fits/iql-s2/checkpoint.pt | 284639 | c80f6e68cdc6e61fb21d2114ff77aa2067bff5e2d518e172c71ae2ff1a01c01a |
| results/m4_fits/iql-s2/diagnostics.json | 207492 | 38e9885d5668d15d3051fc2ee50cbd2fb23fb92605b4aaf6b1f160bbb47d177e |
| results/m4_fits/iql-s2/isolation.json | 1030 | 9cc8bf0a623ce2fcf9954500dffe7a1aa27aa91095f6c9833331ed9da2c4ed7f |
| results/m4_fits/iql-s2/run.json | 1533 | 83d216e1344f585cf0afcfc52259ede101c2cda462b84275137f9069b9478637 |
| results/m4_fits/set.json | 4211 | 42b7dbb8e21aba94678a62b99d136b6de0ce93050f2432cf353d8839fdb663d3 |
| results/m4_fits/verification.md | 5093 | 8bcc86e1a160750aa82a5d921b4e4239bb4bfe11c4ea5e7acabb89c37e49dacc |
| results/m4_fits/verify.py | 4428 | ee83864ef84c675c2e5eaceb1cc04ba47c80453ac0526dc4a91db9c24d062120 |
| results/m4_notebook/verification.json | 1724 | f12ccfe481115206b372a374b0e4a0efc386315ceb2384362612d5be060e8c23 |
| results/m4_preflight/collection.json | 15916 | 93399729705b2fae979e514c9f0fbbb88b357a3331f4081f98a25b9e4583d36a |
| results/m4_preflight/excluded_ids.json.gz | 86905 | e30b3b5459326c7e612e939788783f870307c955a6c3962639fc18682bcc1553 |
| results/m4_preflight/historical_sources.json.gz | 8299 | a90cac60ba92e32a8ebc9ca5c1ee18c04f5799fcb1b82827cc2138dda65a0daa |
| results/m4_preflight/preflight.py | 16268 | cd154d6ca97638994e49aaf8f5ad82ff374798311e179cde29f3fd050e3765e3 |
| results/m4_preflight/regression-verified.json | 6188 | 375e70a40b9c5bbcec83c33f5411e541436510137ed7cb9823e7163dacc7790d |
| results/m4_preflight/regression.json | 6205 | 168a223793a405fc0b1df0e464716ed622bbca29f6265ea86e5ce6f4f918a67c |
| results/m4_preflight/synthetic.json | 8183 | 2d85a9942c56ea09a6854a15d11d37cab07970c19ff0ec927930668f7b442120 |
| results/m4_preflight/verification.md | 13744 | 2f9c6b26206ffcf5d3ae746b36c513795067308927037dcb6628b18115b2ec4b |
| notebooks/00_reference.ipynb | 122243 | ca61f4da8bbd618b1352c249330a4f36e6f2f19b18a9c47aad8a77b8d0f38107 |
| notebooks/01_football_end_to_end.ipynb | 213921 | 5d20b00a1a0a6fa18f084a5b8a055ea7711c49370963f817936702b8b1afc6b5 |
| notebooks/02_m2_readiness_archive.ipynb | 1370932 | 43c2759729e7e253dca63efd356b13d22ac578dbdd6422a4f3aba4ab7a405aa2 |
| notebooks/02_online_learning.ipynb | 158593 | cb086d7597d6be53f759c171e8b9eb9312fafba587837952068667f13181e43a |
| notebooks/03_evaluation.ipynb | 215001 | 99d92926e22ef18d6944b0a99b6620e64ee3fbee449c4870c083a99c76c0a4c2 |
| notebooks/04_offline_learning.ipynb | 205140 | 526a2457ade88724c677f7d207efb65693def134d29217bc44d1979da5c55e5a |
| notebooks/05_data_calibration.ipynb | 243273 | 332e8eaccb92d04a0f3e350cc534251ec6acd3208ffd63a016221aa7aaf2e2b8 |
| configs/m2_action_sandbox.json | 422 | 23778cc2256d05589ac55d41262b8af7d05baa8e7a828158b4cfedabb9f6eb62 |
| configs/m2_diagnostics.json | 478 | a209fc6744666001cf9f810f5e4e48cd7ae1683617fab9c1c820e4c204b67833 |
| configs/m2_optimization_sandbox.json | 1253 | 5850d0abe45a09ad2c91c9e9faae69a0f8ed722ce4611c5518ee786bbb340cdc |
| configs/m2_readiness.json | 1572 | 959c0e274839600db7c35627268a9b1db0a12bb566865227bafc692bdc5211c4 |
| configs/m2_reward_sandbox.json | 391 | 0b974489016a9997afa2910497dc49a693bb91133aa999abbf975369e1cfc8fb |
| configs/m3_official.json | 3978 | ad054ab63c9de8fc16b48281a61e4786447e6248c821c9b41655764d706d6644 |
| configs/m4_offline.json | 2392 | 6d2b9ac15ff98226d3d4d685ab5e4d7e7e7b4ec34986575d8111093fd7a55e9a |
| configs/ppo_smoke.json | 553 | 8b20dd2a7aff9fa8e39204f0f729a16937bec45f1004270231050d233ade8bfc |
| football-1v1-rl/artifacts/diagnostic-trajectory-preview.png | 50237 | 541169ec7982d9f6ee0bf174e8d244f39475474b2add4c14314705ce3a2249da |
| football-1v1-rl/artifacts/m1-reproduction-96_110y_/m1_ppo.zip | 71185 | a748fee719c2be67d1fb7cdd2a3ff8ede6c6ea3a88323644e50451aeed669de6 |
| football-1v1-rl/artifacts/m1_ppo.zip | 71185 | 970803fc6c2837bdf9edf9a6754f281a5536b7a31a38a3a0af8d9b1d61600fb5 |
| football-1v1-rl/artifacts/m2-action-v1/a0-distance-17-x_0o4960/m2-action-v1-a0-distance-ppo-extended-s17.zip | 71314 | b0800c6fd309a82aad0d87c3e1e38bc542d63c684d36a417b0a385f37a3be760 |
| football-1v1-rl/artifacts/m2-action-v1/a0-distance-23-xyopfhq4/m2-action-v1-a0-distance-ppo-extended-s23.zip | 71314 | 93dd56bfb6d3de0bc3425809feee3b71268c0a1dfd4c5f6008d5965ccb6067f4 |
| football-1v1-rl/artifacts/m2-action-v1/a1-distance-17-0fxhny2s/m2-action-v1-a1-distance-ppo-extended-s17.zip | 68629 | ea91ff385af05b27c6c646d1854595367ccc0df1e1812ba418a6e07d4146c5ba |
| football-1v1-rl/artifacts/m2-action-v1/a1-distance-23-cy0fwlo7/m2-action-v1-a1-distance-ppo-extended-s23.zip | 68629 | e682735ac73e03fb32c9fbbddef8ce33dfa5966807e53082c07da5f1d62de9c6 |
| football-1v1-rl/artifacts/m2-action-v1/a1-sparse-17-zckl0yp0/m2-action-v1-a1-sparse-ppo-extended-s17.zip | 68629 | effa9dd123da407c07684a5ed6afdf8918c3144ee8da47fea82d13980a29cdf5 |
| football-1v1-rl/artifacts/m2-action-v1/a1-sparse-23-2x5lljot/m2-action-v1-a1-sparse-ppo-extended-s23.zip | 68629 | 85ffb36d309eb74a630d79591ff418fbe0eb67e74268d4f6e566717676af274b |
| football-1v1-rl/artifacts/m2-action-v1/a2-distance-17-odpb3ekx/m2-action-v1-a2-distance-ppo-extended-s17.zip | 67075 | 9013865bd2061ee2e6f3115ce98f1f72476900d2a499a5b7d4879614474aac43 |
| football-1v1-rl/artifacts/m2-action-v1/a2-distance-23-hnlmwe4m/m2-action-v1-a2-distance-ppo-extended-s23.zip | 67075 | 250593d5b70cddfe5543c17e1c416780be27ebba372e9d10cff1667a9858142a |
| football-1v1-rl/artifacts/m2-action-v1/a2-sparse-17-lcd6aesh/m2-action-v1-a2-sparse-ppo-extended-s17.zip | 67075 | 2e8c31aacb3ae9356184133737810a5f82c0fb3b807c6ee279566523497fd77c |
| football-1v1-rl/artifacts/m2-action-v1/a2-sparse-23-lknoeje7/m2-action-v1-a2-sparse-ppo-extended-s23.zip | 67075 | 0585f9e182a41d47435ae031cacd81c592f35a032682ea2708d11220f3b0730f |
| football-1v1-rl/artifacts/m2-action-v1/sac-distance-17-om59lf7b/m2-action-v1-sac-distance-sac-extended-s17.zip | 120584 | 560b5fded95d3ce234667b51dccbf9915d077e55865c6fd4407e231fe503e1c1 |
| football-1v1-rl/artifacts/m2-action-v1/sac-distance-23-n9c3falb/m2-action-v1-sac-distance-sac-extended-s23.zip | 120580 | 381b59eea90ef2ab4b66f8ab3a8ba7a1c83856bffd853f7efc7e58d6250a30c3 |
| football-1v1-rl/artifacts/m2-distance-shaping-v1/ppo-241kdt1s/m2-distance-shaping-v1-ppo-extended-s23-transition-rewards.npz | 369391 | c18dbe99c273ead7b5f966c6c36a7a63595dbce13f803eb8aa07d8c183339b4c |
| football-1v1-rl/artifacts/m2-distance-shaping-v1/ppo-241kdt1s/m2-distance-shaping-v1-ppo-extended-s23.zip | 71314 | d0cf391bbb715dda6bc465f78c631de8d75ff24b3478263825eb46f50311cdcc |
| football-1v1-rl/artifacts/m2-distance-shaping-v1/sac-5gbdlc6a/m2-distance-shaping-v1-sac-extended-s23-transition-rewards.npz | 368713 | 8815ae0a8f9652934d51460aa6ec5d4e62f469082d6d91c38e76864644f1850c |
| football-1v1-rl/artifacts/m2-distance-shaping-v1/sac-5gbdlc6a/m2-distance-shaping-v1-sac-extended-s23.zip | 120580 | ab08e44e5d649e59a3b8a1aa4d7d8bd0812446d1b1330e741343bca676eab594 |
| football-1v1-rl/artifacts/m2-learning-diagnostic-v1/training-6unh6ra7/m2-learning-diagnostic-v1-ppo-extended-s17.zip | 71314 | b648be93039245ea4241e696877249634658610aa3e905135d2e1e7c4ead3842 |
| football-1v1-rl/artifacts/m2-learning-diagnostic-v1/training-6unh6ra7/m2-learning-diagnostic-v1-ppo-repeat-s23.zip | 71311 | 0b13c634c93e37799c96016e5456b8766f9d830e51b356b114860a54ddd91ab9 |
| football-1v1-rl/artifacts/m2-learning-diagnostic-v1/training-6unh6ra7/m2-learning-diagnostic-v1-ppo-repeat-s41.zip | 71307 | f1009ac0fc474db5fcefd374d946bb5723fa9edeb020b5432a8ccedb84fa4f3a |
| football-1v1-rl/artifacts/m2-learning-diagnostic-v1/training-6unh6ra7/m2-learning-diagnostic-v1-sac-extended-s17.zip | 120584 | 2024aecfcdc2a834a335291c66e2dabe9bb67163352fa2f840fde7e513d2472b |
| football-1v1-rl/artifacts/m2-learning-diagnostic-v1/training-6unh6ra7/m2-learning-diagnostic-v1-sac-repeat-s23.zip | 120576 | 2010a18a0f183cf2c8a5be5176a945432088b9456cb8c90037ba06577f82c36c |
| football-1v1-rl/artifacts/m2-learning-diagnostic-v1/training-6unh6ra7/m2-learning-diagnostic-v1-sac-repeat-s41.zip | 120580 | 50303abf327bc3c36dc690e12b1202d37a8445e19c926e3d84558c13a9f297a2 |
| football-1v1-rl/artifacts/m2-optimization-v1/b1-17-ptoyfjq1/m2-optimization-v1-b1-ppo-extended-s17.zip | 67075 | 15f999ed73ae2b47620ac33a3d77b3b5b19bb8cd7f2eed3053b372c0cb59ac07 |
| football-1v1-rl/artifacts/m2-optimization-v1/b1-23-6w7frud4/m2-optimization-v1-b1-ppo-extended-s23.zip | 67075 | 53d666bdea56909c960b022c9ad756bdbfcfdcba0cab2cfdc81e7be09e42b5f8 |
| football-1v1-rl/artifacts/m2-optimization-v1/b2-17-8kd9emex/m2-optimization-v1-b2-ppo-extended-s17.zip | 67076 | 4f18556cedb20477c2bbe026c403cf008d47f8b6f444e2b8057023307fef5985 |
| football-1v1-rl/artifacts/m2-optimization-v1/b2-23-fikbcc69/m2-optimization-v1-b2-ppo-extended-s23.zip | 67076 | de3775701180aea6ec2efef84db7f73fd9695244e4c864fe954ccc42cc7cf788 |
| football-1v1-rl/artifacts/m2-optimization-v1/b3-17-fhblo6aj/m2-optimization-v1-b3-ppo-extended-s17.zip | 476159 | a7f7bddc8460872ca8cf1c53bca77e50abff45e425b797d7c678afe56f635b78 |
| football-1v1-rl/artifacts/m2-optimization-v1/b3-23-vs7t1pra/m2-optimization-v1-b3-ppo-extended-s23.zip | 476159 | ddb1741bd3d1ede6ddc5133fd02ace8abeed4b213d2d188111377826c37d1dba |
| football-1v1-rl/artifacts/m2-optimization-v1/b4-17-eu39j9ip/m2-optimization-v1-b4-ppo-extended-s17.zip | 68629 | 2c5c13661c1b489eabc14ddddedc67a533273d595c0c2d241dbe14aeff7b3f6b |
| football-1v1-rl/artifacts/m2-optimization-v1/b4-23-kx5qnz8h/m2-optimization-v1-b4-ppo-extended-s23.zip | 68629 | b3703c64d2390902c2c5e3d91f9a5c5e1ea4d978dde4ff939b2e297fd4a96045 |
| football-1v1-rl/artifacts/m2-provisional-v1/readiness-45him9ia/m2-provisional-v1-ppo-smoke-s17.zip | 70785 | f2d990527e9bd990c97d66b3b57a4002bfa65a4f37d54b3f36c5a435b9a9e309 |
| football-1v1-rl/artifacts/m2-provisional-v1/readiness-45him9ia/m2-provisional-v1-sac-smoke-s17.zip | 120092 | c4b921139e55074ebdaa627d29d255574b51a8f43f1e801b5817c41e8751b0dc |
| football-1v1-rl/artifacts/m2-provisional-v1/readiness-52_1ccd4/m2-provisional-v1-ppo-smoke-s17.zip | 70785 | 6a56778f66627149061f91bbb8b983b90993c01902fd15333da25955c4886886 |
| football-1v1-rl/artifacts/m2-provisional-v1/readiness-52_1ccd4/m2-provisional-v1-sac-smoke-s17.zip | 120092 | 04997d83c941108ca4960644b786501645fab487a15dff8110921898f0cb3732 |
| football-1v1-rl/artifacts/m2-provisional-v1/readiness-7jod7zcx/m2-provisional-v1-ppo-smoke-s17.zip | 70785 | 585b7dd3fe845a7bd1719b0c568df13ecc6808f1d7ace8bf89f65c3e941a29cd |
| football-1v1-rl/artifacts/m2-provisional-v1/readiness-7jod7zcx/m2-provisional-v1-sac-smoke-s17.zip | 120092 | b2451197d6b225988cb8b8e4fb32a2d8e0488175d5cfe6dca0e99895bd70bf20 |
| football-1v1-rl/artifacts/m2-provisional-v1/readiness-e52pcpr8/m2-provisional-v1-ppo-smoke-s17.zip | 70785 | 75648620b48334e30bf1a552b2443c5c262e0d4191811e506490146cd95e207e |
| football-1v1-rl/artifacts/m2-provisional-v1/readiness-e52pcpr8/m2-provisional-v1-sac-smoke-s17.zip | 120092 | 062a431aca2eec2eb5e08a98bc62d6c65ea578848aee212a5a79b625fdebd2a4 |
| football-1v1-rl/artifacts/m2-provisional-v1/readiness-hf1gn4x5/m2-provisional-v1-ppo-smoke-s17.zip | 70785 | bded0fca6e88e8b9b69609f1ab67eb30a1c3e36a00010935d8bf9eda35c6fe75 |
| football-1v1-rl/artifacts/m2-provisional-v1/readiness-hf1gn4x5/m2-provisional-v1-sac-smoke-s17.zip | 120092 | 3c1e4e47f277ea44d465b011a0b093eea223c1a124e6b566a9278a80f98c04d5 |
| football-1v1-rl/artifacts/m2-provisional-v1/readiness-m7ht1lyr/m2-provisional-v1-ppo-pilot-s17.zip | 71311 | 12d4bf1ce6a0c946e110eb291a2d775f6bb568727a40e9241bc401ea277c8b0a |
| football-1v1-rl/artifacts/m2-provisional-v1/readiness-m7ht1lyr/m2-provisional-v1-ppo-smoke-s17.zip | 70785 | 521f6eb63cbafda5230d6367c6e90f637a66b2f929ad66b18a0c2cba74bd9e61 |
| football-1v1-rl/artifacts/m2-provisional-v1/readiness-m7ht1lyr/m2-provisional-v1-sac-pilot-s17.zip | 120580 | 298202fdf20744a038809ef40b541e043c5a174557388d6338f0c7812d53dca0 |
| football-1v1-rl/artifacts/m2-provisional-v1/readiness-m7ht1lyr/m2-provisional-v1-sac-smoke-s17.zip | 120092 | eb45f9662bc8c579b55b603279d63e8a30c5e3fd548cb7b99dbe187b5969092e |
| football-1v1-rl/artifacts/m2-provisional-v1/readiness-mktvoxtu/m2-provisional-v1-ppo-smoke-s17.zip | 70785 | 68084db72ba839449639f469fee437c9f9ac67251837cfdcccd9bb96e7536997 |
| football-1v1-rl/artifacts/m2-provisional-v1/readiness-mktvoxtu/m2-provisional-v1-sac-smoke-s17.zip | 120092 | 0fbef77397bf78400f745ca24014ffdb7f12127b33b38546e7c35c434b237333 |
| football-1v1-rl/artifacts/m2-provisional-v1/readiness-pmcmh5d2/m2-provisional-v1-ppo-smoke-s17.zip | 70785 | 6f5a1d6aecf6113848b7abd7c75af8b9b9031ded8febf3ac413b522e68b38290 |
| football-1v1-rl/artifacts/m2-provisional-v1/readiness-pmcmh5d2/m2-provisional-v1-sac-smoke-s17.zip | 120092 | 2a61210ddee9f3416a1057982a819385bdb6a41a1c134d24ac239de9e7ea8ac7 |
| football-1v1-rl/artifacts/m2-provisional-v1/readiness-ud0ybi13/m2-provisional-v1-ppo-smoke-s17.zip | 70785 | 790e75d89ae47afa8b01af8a7b379d8230301153d823745212951ff2cb21b779 |
| football-1v1-rl/artifacts/m2-provisional-v1/readiness-ud0ybi13/m2-provisional-v1-sac-smoke-s17.zip | 120092 | bfe90d584b96fd2ce0463c1fa953f7cebd05a60171e6ceebac62a863021a4315 |
| football-1v1-rl/artifacts/m2-sparse-replication-v1/ppo-rxr1pbna/m2-sparse-replication-v1-ppo-extended-s23-transition-rewards.npz | 12430 | e202f4a566fa9a074181015344885a18e74aedf3b1b1da0d01aa60d3ec4f4763 |
| football-1v1-rl/artifacts/m2-sparse-replication-v1/ppo-rxr1pbna/m2-sparse-replication-v1-ppo-extended-s23.zip | 71314 | 0e80da8049cd1bed4043686a97a7fd46c4065cef4290ca680856c6d34ebe005d |
| football-1v1-rl/artifacts/m2-sparse-replication-v1/sac-ua_j9egs/m2-sparse-replication-v1-sac-extended-s23-transition-rewards.npz | 13346 | 2d733a6047025c6e0708949453239de96eed89901cbdf091e6f6d600c86e1c40 |
| football-1v1-rl/artifacts/m2-sparse-replication-v1/sac-ua_j9egs/m2-sparse-replication-v1-sac-extended-s23.zip | 120580 | 5d6e414f30b261a602cbb9f17ee8a6507c58e93cfa858f191c64c1553e4a0c69 |
| football-1v1-rl/artifacts/m2-trajectory-titles.png | 9848 | 403019de9399da4a10feaf615c993686bbdbc9f187eb9ea9c56b99ce66d98f9f |
| football-1v1-rl/artifacts/m3-official-training.log | 0 | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| football-1v1-rl/artifacts/m3-official-v1/official-01/ppo-s0/m3-official-v1-ppo-official-s0.zip | 476156 | b72d03fdcf6066eca4c7b2fd97f1282bb3b760177593c21574f2ad2fa91c2156 |
| football-1v1-rl/artifacts/m3-official-v1/official-01/ppo-s1/m3-official-v1-ppo-official-s1.zip | 476160 | a795d4384e094c215736795e687d357a6d929ebf1ea8ef44be3ec14e28dc5384 |
| football-1v1-rl/artifacts/m3-official-v1/official-01/ppo-s2/m3-official-v1-ppo-official-s2.zip | 476156 | b23b867b94f6eeb78f2d8e3561e7bf1f348c53e98466eb893c7d43f5481a2404 |
| football-1v1-rl/artifacts/m3-official-v1/official-01/sac-s0/m3-official-v1-sac-official-s0.zip | 120584 | c263552e6868cab2f4bda3da2ad698154898d999631e95436c6d19b00dd7cf9c |
| football-1v1-rl/artifacts/m3-official-v1/official-01/sac-s1/m3-official-v1-sac-official-s1.zip | 120584 | 87c63f4cd3e84ec9bb08a26e164458e2b32079d001f691e645bbdf3da09911f7 |
| football-1v1-rl/artifacts/m3-official-v1/official-01/sac-s2/m3-official-v1-sac-official-s2.zip | 120580 | 5b9d611a73c5f60d5f1b21fb2db0793c6719cca6cf707e007787ceb0d0c1c635 |
| football-1v1-rl/artifacts/m3-official-v1/preflight-907/ppo-s907/m3-official-v1-ppo-preflight-s907.zip | 475754 | 89dd1fe398ddce59bb40af950abe302f99f48b0d693c5cc40e755ae86417273e |
| football-1v1-rl/artifacts/m3-official-v1/preflight-907/sac-s907/m3-official-v1-sac-preflight-s907.zip | 120176 | f789946ad5b176d0684d9fbac16a52a462bc51369f78901861ee6b34fb98b4ff |
| football-1v1-rl/artifacts/m4-mixed-paired-v1/dataset-01/transitions.npz | 634162 | 9cc8b63ce4f3c3d18c28657a900903686f75482de556b328b7c732816217eae2 |
| football-1v1-rl/artifacts/m4-mixed-paired-v1/official-fits-01/bc-s0/checkpoint.pt | 28047 | 4d74d85b15f886f6e480cda068697109adf0a47e32753be16b57a7c3a0fa9fd5 |
| football-1v1-rl/artifacts/m4-mixed-paired-v1/official-fits-01/bc-s1/checkpoint.pt | 28047 | c1d492c6ad6d9512c9eb3fc2922d909fd2d8107e977ce8f3ac48fe3e0f061e4e |
| football-1v1-rl/artifacts/m4-mixed-paired-v1/official-fits-01/bc-s2/checkpoint.pt | 28047 | 464050303a9789231554492e1e25506fd199bbe049f3d5d69b65956816903882 |
| football-1v1-rl/artifacts/m4-mixed-paired-v1/official-fits-01/iql-s0/checkpoint.pt | 284639 | 0a87ce62d523b7c83599e2a8958d793ea8d19f9371aaa36a8048a097f5b0603c |
| football-1v1-rl/artifacts/m4-mixed-paired-v1/official-fits-01/iql-s1/checkpoint.pt | 284639 | 6f562ff5668feeb57f44d9091307e623fdad44cb3441182cda6693dce1d975aa |
| football-1v1-rl/artifacts/m4-mixed-paired-v1/official-fits-01/iql-s2/checkpoint.pt | 284639 | c80f6e68cdc6e61fb21d2114ff77aa2067bff5e2d518e172c71ae2ff1a01c01a |
| football-1v1-rl/artifacts/m4-phase-b/empirical/transitions.npz | 16650 | 4792eca2983123a98bccfbb3d7c87a96b2b72ba783497bc2f11d7ebce0cb55a7 |
| football-1v1-rl/artifacts/m4-phase-b/synthetic/bc-1/checkpoint.pt | 28047 | ed81b31a4997f31bf9b233ac5435c7831ffb1ecd6149620f53302ac308932fa3 |
| football-1v1-rl/artifacts/m4-phase-b/synthetic/bc-2/checkpoint.pt | 28047 | ed81b31a4997f31bf9b233ac5435c7831ffb1ecd6149620f53302ac308932fa3 |
| football-1v1-rl/artifacts/m4-phase-b/synthetic/fixture/transitions.npz | 38929 | b99243fe15c3dea095af78f329f4ad2804b91546210da51841652f4167ba788e |
| football-1v1-rl/artifacts/m4-phase-b/synthetic/iql-1/checkpoint.pt | 284703 | 9c599d433ab353f2afae051407f4eac5e29dd58ee81957524c3c0d5952a660f0 |
| football-1v1-rl/artifacts/m4-phase-b/synthetic/iql-2/checkpoint.pt | 284703 | 9c599d433ab353f2afae051407f4eac5e29dd58ee81957524c3c0d5952a660f0 |
| football-1v1-rl-m3/artifacts/m3-official-v1/preflight-907/ppo-s907/m3-official-v1-ppo-preflight-s907.zip | 475754 | 89dd1fe398ddce59bb40af950abe302f99f48b0d693c5cc40e755ae86417273e |
| football-1v1-rl-m3/artifacts/m3-official-v1/preflight-907/sac-s907/m3-official-v1-sac-preflight-s907.zip | 120176 | f789946ad5b176d0684d9fbac16a52a462bc51369f78901861ee6b34fb98b4ff |

</details>
