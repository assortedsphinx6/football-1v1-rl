# Master Coordinator 02 — Retirement and Successor Handoff

**The Art of the Finish — FINM 33165, University of Chicago, Autumn 2026**  
**Prepared December 4, 2026 (Chicago); successor: Master Coordinator 03.**  
Professor Niels Nygaard; final presentation Monday December 7, 3 PM, 10 min + 5 min questions, all four teammates participate. User also has FINM 33100 final Dec 9 6–8 PM; avoid consuming all study time. This record ends at the accepted M0–M4 closure and planned retirement, before further failure-mode experiments. Codex rate-limited until 9:30 PM Chicago Dec 4 as reported by owner. No automatic execution on reset.

## 0. Read first: authority, boundaries and current next action

- [Integrated main](https://github.com/assortedsphinx6/football-1v1-rl/tree/1c82861d5062ea5e2f39d749b05f37de68e16413) = `1c82861d5062ea5e2f39d749b05f37de68e16413`. Scientific parent `27527610ce9f31cf62d5ba95ccd2f526e74a1114`, tree `3ec68f974665be768d20587c543038d6204f12b1`. 233 tracked files, only README.md, AGENTS.md, PROJECT_SCOPE.md, TODO.md changed in status commit. Independently checked remote tree and parent. M0–M4 accepted, integrated, preserved. All original scientific authorizations consumed.
- [Coordinator 01 historical record](master_coordinator_01_retirement.md) covers Nov30–Dec3 through `a9b3bf94dad40ea7fea345ebc8e663fa54670b0c`. Read it for original scope, decisions, M0–M2 source and tests, failed variants, rationale and missing evidence. It is not a current execution plan. Original upload 89,557 bytes SHA-256 `bf55093e0cde0ceaad39ead839c79fa175b224e68b76e319b5a803a8494a98b1`.
- [Living research register](m3_failure_mode_investigation.md) in this same documentation revision is H1–H15, A01–A34. Previous pinned register `afcdc52669d4a47c05f938c8c381318adcbd15db` remains valid history; main's link refers to that reviewed version. Read latest section 12 for closure and historical crosswalk. Keep the register the single follow-up action inventory; do not duplicate in TODO.
- [Handoff index](README.md) distinguishes active and historical work. Docs branch `docs-dec4-handoff-refresh` remains separate from main; never merge wholesale without owner approval. Check actual remote heads and teammate deliveries before asserting status. A newly reported handoff takes precedence over this snapshot.
- **Next action:** initialize Coordinator 03, review both retirement records and integrated main, confirm accurate reconstruction. Then owner sends Gate A (Appendix A) on **High** in a **new Codex conversation** using a separate worktree at integrated main. Gate A only read-only source/saved evidence/literature audit and report; no simulator construction, rollout, new gradient probes, fitting or environment changes. Pending Codex reset and owner submission. Presentation work can proceed in parallel from frozen evidence. No new experiments authorized by the retirement handoff.
- Historical coordinator chats should be retained and renamed retired only after successor verification. GitHub is source of truth; ChatGPT memory or chat excerpts alone are not sufficient. Do not claim access to owner's Mac, to teammate work not received, or to unrecovered transcripts. Separate historical reports, actual execution, independent arithmetic/source/hash review and independent runtime replication.

## 1. User intent, scope and project management

Owner explicitly wants to investigate all plausible failure mechanisms, even lower-value ideas, rather than present half-explained results. The initial coordinator emphasized finishing with a controlled study; the owner clarified that a frozen recoverable baseline enables deeper investigation, not a reason to stop. Both principles apply: preserve original experiment as control; separately version any justified correction or extension. If a genuine defect is identified, report exact source and impact, seek approval for a correction, do not silently replace original results. If an intervention fails, keep the negative result. Do not weaken heuristics or tune on final banks to force learned policy superiority. Do not imply all hypotheses must be causally resolved by Monday; disposition every item, openly defer unresolved tests. Keep quality high despite Codex limits; no automatic retries or reduced-quality shortcuts.

M0 reference mathematical reproduction; M1 separate stylized 2D 1v1 finishing environment; M2 training readiness, calibration and diagnostic experiments; M3 matched online PPO/SAC learning and final generalization; M4 paired offline BC/IQL from fixed mixed-quality demonstrations. The reference is IITK CS698R Penalty Shot Keeper at `c70199b72f7ac15f4c0ec2b45b736d41036eb08e`. Original lateral keeper, continuous puck steering, no independent shot; 47 flattened features (4 continuous + 36 counter + 7 streak); six equivalent reference scalars; reference greedy +1 across listed opponents, DDPG/TD3/PPO sine +1/+1/.96 per table. No verified reference SAC score or old learning rerun. Enhanced task not realistic football physics or conventional penalties. Course guidance permits AI and non-finance work, values interesting research and execution, not a requirement for a winning RL policy. Actual project choices and budgets are ours. Private course captions, slides, notebooks, homework and raw private artifacts remain private.

User operating preferences: technical, independent judgment, challenge assumptions; explicit decisions, alternatives, blockers and limitations. Codex primary implementation/local execution/Git operations/artifact preservation; coordinator independently reviews GitHub evidence, performs research, writes prompts, checks scientific validity and owns gate decisions with owner approval. Direct connector documentation publication is a narrow explicitly approved exception, not blanket permission to change repo code. Always specify Codex effort (Low/Medium/High/Extra High), same/new conversation and exact checkpoint before each prompt. Incremental phases; never authorize later phases prematurely. User generally wants critical tasks personally controlled. Teammate informal messages lower case without punctuation. Do not send emails/messages unrequested. No unnecessary admin trackers; current scope + TODO + research register + handoffs only. No background promises.

## 2. Scientific environment and evaluation contract

25×24 m pitch, goal at x=25 strict y∈(−3.66,3.66); dt=.05 s, attacker longitudinal start depth14–20 m, y±5; keeper (23.5,0) stationary, x13–24.5, speed4.5 m/s, accel8 m/s², combined reach.7 m. Dribble3–6 m/s, release longitudinal depth8–12 m or5s, straight shot15–25 m/s to legal aim±3.4; horizon8s/160 steps. Swept earliest contact vs goal/boundary, exact legal goal tie wins, starting contact, ball-center ground model; no rebound, 3D, dive. 14 normalized observations A/K/B positions and velocities, phase/time; sampled steering, release and aim hidden. Two Box commands desired velocity, disk cap then acceleration/walls. No privileged opponent state. +1 save/interception/miss, −1 goal, 0 ongoing/technical trunc; gamma .99. On-target aim structurally yields zero misses in these experiments. Prevention=(S+I+M)/resolved, conditional save=S/resolved shots (excludes I), mean resolved return=2P−1, truncation separate. Direct and dribbling train equal (drib heading sinusoidal amplitude .35–.75 rad, frequency .45–.85, phase uniform). Adaptive moves straight until release then chooses five aims max clearance from current keeper to shot segment, ties seeded; does not react before release. Heuristics stationary, fresh seeded random, greedy chase, rush leads moving ball, angle bisector (depth min5,.35 ball depth); rush and angle forecast constant feasible commands post-release. Strong prior geometry, no hidden future. Physical assumptions not fully calibrated.

Scenario banks: sampled training [1,000,000,901,000,000), parity even direct/odd dribbling; development [910000000,910000100) reused (known/tuned); final IID [920000000,920001000) 500 each; held-out adaptive [930000000,930000500). Original official final banks revealed, never reuse to tune or claim pristine confirmatory extension. Future distinct prospectively frozen bank namespaces checked against historical IDs and each other; historical counts-only logs limit proof of total disjointness. All final policies fixed endpoints; all seeds reported. Paired approximate normal intervals stratify direct/drib with equal weights, conditional on fixed trained policies, not across-training-seed uncertainty; no multiple-testing correction. Seed mean and sample SD distinct. Zero-variance interval not equivalence. Compare equal interactions not equal optimizer work/compute. Online-offline comparison secondary and noncausal due to different information/training.

Calibration accepted Dec3: [89367a9](https://github.com/assortedsphinx6/football-1v1-rl/commit/89367a9bedb4168ff569aceae57e87646e943779) integrated `3b813953ae37b1a74d0754a6c243dd03eb230903`; StatsBomb128 matches,90 eligible open-play footed flagged 1v1 shots (13 central), nominal/affine median depth8.18/7.83 all,10.24/9.80 central; two Metrica matches,17 keeper clips,14 planar flight proxies, zero verified ground-only flights. 137 source files same-author rerun byte-identical, not independently executed. No empirical reach/acceleration fit. 2600 historical sensitivity encounters: greedy reach .5/.7/.9 =67/81/88%, rush69/75/85, angle43/56/67, stationary30/35/41; dt smaller effects but decision frequency changes. Reset/selection/coordinate caveats in H9 and Coordinator01 §10. No duplicate calibration. Source attribution/assets still unconfirmed. Historical M1 attribution correction: 36 saves+12 interceptions on64 IDs was greedy, not PPO; PPO10 saves there, separate128-ID PPO34 saves.

## 3. Historical learning diagnostic inheritance

Coordinator01 is authoritative for rationale of A0/A1/A2 and B1–B4 selection. B3 tied B1 mean42% on reused two-seed development bank, selected for worst39 vs35 and AUC37.48 vs35.40. A0 almost constant clipped commands (99.6/99.97% pre-release) vs A2 transformed sample and B3 conservative positioning: distinct mechanisms. A2 seed23 53 training interceptions, B1 seed23 44, despite later B3 no interceptions. Supervised small32×32 actors fit greedy relabeled counterfactual actions and reach75/78%, not formal M4 BC; 128×128 label MSE better but dev73/71. Capacity explanation weakened, critic/optimal policy not resolved. Frozen GAE pre-release EV .00356/.09089, subset cosine lambda .95/.98/1 .793/.514/.313 and .378/.419/.243; no higher-lambda training test; not actual B3 gradients. Potential shaping seed23 PPO4→21%, SAC74→48; IITK-distance adaptation 548/549 goals positive shaped reward and goal-side wall, rejected. Sparse retained deliberately, asymmetric penalty/alternate gamma untested. Historical SAC seed17/23 first I34,835/33,658, endpoint70/74% at102,400, early collapse also historical; official seeds distinct. Retrieve owner-held `independent-ppo-diagnostics-18b8708.zip` size30,639,778 SHA-256 `b4159845116bf293f5de801296a717a96ca08bd95f4fc5c401cbeab357b8dd95` (37 inventoried artifacts), inspect backup aliases, do not presume unavailable or rerun. No full original transcript; historical scope/reports and results preserved by Coordinator01 with limitations.

## 4. M3 official execution, source and outcomes

| Checkpoint | SHA / evidence |
|---|---|
| M3 training source merge | b16aef38ce4bdbf63138b597cc0b4fbccd8ebab3 |
| Training evidence | 0b313d936c8e4bb6752ef1d50a9a0fbfec022e84; merged a07c8e0f7a2e4e0bb42fcafe979288eca29450bc |
| Final evaluation package | 0e999d2a32dafa14711877ac003fccd63ddfaa60 |
| Official notebooks02/03 | dba3a26d2de9ffe69678946cc087b7ded5d97e35 |
| M3 closure | 615b96c9e4b75461eeb52b90728ebf2f0b1f9fe7 |
| Config `configs/m3_official.json` | m3-official-v1 SHA-256 ad054ab63c9de8fc16b48281a61e4786447e6248c821c9b41655764d706d6644 |
| Training set manifest digest | 26a0eca2aed8835b25ed8221d8b001e2983af5c2217872890153b092b920f09a |
| Training provenance digest | b54817dfe42bfa4d1870d2061760d50bff58cb6e2de76b0b8cf49e6e79a0e7d9 |
| Raw final episode ledger SHA-256 | 1500a863a3db60d7b9bc6ca73514ff56e5b8c115d7e2170dade9c3397d844055 |

PPO B3 transformed tanh Gaussian, latent buffer and correct log likelihood/entropy,128×128 actor/value, rollout2048,batch256,10 epochs,lr.0003, clip.05,targetKL.03,ent.01,GAE.95,vf.5,grad.5,no gSDE. SAC SB3 MlpPolicy32×32,twinQ,replay100k,warmup512,batch64,lr.0003,tau.005,gamma.99,train_freq1,grad1,automatic entropy target−2. Python3.11.4, numpy2.2.6,gymnasium1.2.2,torch2.9.1,SB3 2.7.1,matplotlib3.10.7,pytest8.4.2,ipykernel7.1.0,nbconvert7.16.6,pandas2.3.3,pillow12,setuptools80.9.0,CPU single thread; actual manifests authoritative. Seeds0,1,2, streams38101/2/3 paired by episode prefix, serial PPO0,SAC0,...;204800 interactions each total1,228,800. Development100 at0/every20480 total6600 evaluation episodes. Separate official training and final evaluation authorized and consumed.

| Dev checkpoints (0 then 20,480 increments) | Prevention % |
|---|---|
| PPO0 | 35,37,31,35,34,36,40,45,46,50,51 |
| PPO1 | 36,34,34,34,35,36,37,42,42,43,43 |
| PPO2 | 36,38,36,37,38,34,36,42,42,45,45 |
| SAC0 | 36,14,35,38,33,40,36,42,47,45,53 |
| SAC1 | 38,10,41,53,59,58,62,75,67,73,66 |
| SAC2 | 43,7,34,45,51,46,51,47,50,46,52 |

Mean normalized AUC PPO.3873 SD.0103 vs SAC.4497 SD.0904; endpoint dev46.33/57.0%. Mean training duration PPO89.14s vs SAC732.47s (~8.2×), separately dev time; PPO8000 actual joint Adam vs SAC204288 actor and each critic/temp optimizer (25.54× actor steps; 6.38× minibatch uses). SB3 _n_updates not Adam. Completed train episodes PPO G/S/I 3306/1272/0,3280/1302/0,3254/1345/0 total13,759; SAC3150/1399/0,2279/2244/464,2838/1758/0. Tail lengths PPO8/7/32 SAC10/55/25 not completed. SAC1 first training I33957; late I14–17%, shorter episodes, more scenarios. SAC2 no training I but final I proves direct I experience not necessary. Early alpha initially1, at20480 .00271/.00268/.00272,40960 .000325/.000337/.000344,102400 .000376/.00114/.000604,204800 .000590/.00279/.000363. Approx exp(−.0003×19968)=.00250 if constant negative log-alpha steps; close numerically, not proof of why collapse. Temperature not entropy, stochastic training vs deterministic eval differ. Initial deterministic actor may approximate stationary, not learned skill. Final PPO small KL .000395/.000321/.000479, clip5.75–9.63%, EV.226/.260/.222, latent SD.896/.890/.893.

Final evaluation16,500 encounters,691,717 steps,112.841830875s, no misses/truncs. Full source [results/m3_final](https://github.com/assortedsphinx6/football-1v1-rl/tree/615b96c9e4b75461eeb52b90728ebf2f0b1f9fe7/results/m3_final). Exact results:
| Policy | Direct% | Drib% | IID% | Adaptive% | IID G/S/I | Adaptive G/S/I |
|---|---:|---:|---:|---:|---|---|
| PPO0 |36.4|38.6|37.5|0|625/375/0|500/0/0|
| PPO1 |30.8|33.4|32.1|0|679/321/0|500/0/0|
| PPO2 |31.6|34.2|32.9|0|671/329/0|500/0/0|
| SAC0 |40|42|41|0|590/410/0|500/0/0|
| SAC1 |74.8|70|72.4|27.2|276/552/172|364/33/103|
| SAC2 |47|46.4|46.7|4|533/446/21|480/8/12|
| Stationary |23.8|25.4|24.6|0|754/246/0|500/0/0|
| Random |27.6|27|27.3|0|727/273/0|500/0/0|
| Greedy |71.6|76.2|73.9|34.2|261/501/238|329/38/133|
| Rush |82.8|85.2|84|42|160/597/243|290/76/134|
| Angle |54.6|54|54.3|.8|457/543/0|496/4/0|

Mean PPO IID34.1667 SD2.9143, adaptive0; SAC53.3667 SD16.7279, adaptive10.4 SD14.686; paired SAC−PPO IID +3.5,+40.3,+13.8 mean19.2pp; adaptive0,+27.2,+4. SAC1 IID−greedy−1.5 CI[−4.74,1.74], adaptive−7 [−9.62,−4.38]; vs rush IID−11.6 [−14.11,−9.09], adaptive−14.8 [−18.01,−11.59]. SAC1 103/136=75.7% adaptive preventions via pre-shot I. SAC1 contributes70% paired IID difference,87% adaptive; descriptive leave-one-out only, not removal. Generalization gap severe for all, not unique to learners. Adaptive direct pre-shot script same conditional physical draw; IID/adaptive different IDs cannot isolate causal aim effect. Some shots unreachable from actual keeper state at release. Terminal geometry not frame trajectory.

Coordinator verification: JS independently decoded gzip CRC/SHA training ledgers34,497 rows,198 summaries,6 tails; final16,500 rows,44 groups132 intervals; exact tree comparisons, official notebooks and five embedded figures inspected. Codex runtime/test/reload evidence accepted; no independent full simulator or PyTorch rerun, empty train log limits independent elapsed clock. Local primary and M3 sibling retain checkpoints; official terminal ledgers do not contain full paths. Historical M2 matched trajectories direct/drib both seed17 pilots goal and greedy I, extended SAC direct I and stationary drib save; no fabricated official SAC1/PPO trajectories. New rollout only separately authorized.

## 5. M4 frozen protocol and accepted evidence

| Gate | Exact accepted commit | Tracked file count |
|---|---|---:|
| M3 closure | 615b96c9e4b75461eeb52b90728ebf2f0b1f9fe7 |162|
| B preflight | e679ec1d79f3d91527a050d6404062e0b5e4b212 |176|
| C1 dataset | 5d0e5f786612f6cb0415519f08b353c343c64400 |189|
| C2 fitting | 16b66bc8a970a22149a8255056f88816de7e8337 |218|
| D1 evaluation | e5032a1f72f009c872b81c7a9899f1456fc6105e |231|
| D2 notebook | 27527610ce9f31cf62d5ba95ccd2f526e74a1114 |233|
| Final status | 1c82861d5062ea5e2f39d749b05f37de68e16413 |233|

M4 config `configs/m4_offline.json` m4-mixed-paired-v1 SHA `6d2b9ac15ff98226d3d4d685ab5e4d7e7e7b4ec34986575d8111093fd7a55e9a`. 300 episodes:120 greedy,60 each rush/angle/random, half direct/drib. 60 common starts all4,60 extra greedy; PCG64(48101) draws train bank, fixed parity cells30 each common/direct,common/drib,extra/direct,extra/drib; reject enumerated prior IDs. Random48102 per-ID; split PCG64(48103) each30 first24 train6 val; no same-start overlap. No adaptive demo, no learned demo. Observation/action/reward/next_obs float32, boolean flags, scenario int64, ep/step int32, behavior/opponent/split/outcome uint8, exact submitted not effective velocity. No metadata features. Train240/96 starts/9245rows, val60/24/2188rows. Gate each train opponent >=10 pos/neg and >=50 flight rows, combined >=10I, no technical trunc. Uniform row weighting, not uniform episode. Train G/S/I86/122/32, val29/25/6, prevention64.17/51.67%, zero direct validation I. Train greedy/rush/angle/random prevention75/85.42/62.5/22.92%, row shares37.67/18.51/21.30/22.52 vs episode40/20/20/20. Train direct80pos40neg594flight,drib74/46/661; all gates passed. C1 exactly one collection6.327s, 11,433 rows,120 starts. Exclusions20,366 enumerated; historical count-only limitations. Independent step recorder matched all ordered digests. Original NPZ published.

| Authentication | SHA-256 |
|---|---|
| Dataset manifest | 1486614c9bbe60b0105bcad2685a08fe27615c43ba9ae6ca0fc450ac3128b77b |
| NPZ (634,162 bytes) | 9cc8b63ce4f3c3d18c28657a900903686f75482de556b328b7c732816217eae2 |
| Array fingerprint | 6639203c371447b114540ed91bcb2e6633a4827d7ddc26584a05d2a03592d450 |
| Train partition | 84371926b97bd2aa36d3d1f8ae773d0cd93b9ead74cd8be5ee5f68620c6abad9 |
| Validation partition | e16f15b32e276fdc4b8133ff03d57497504b7702d278442a32ca6242bd80109a |
| Fit set | 42b7dbb8e21aba94678a62b99d136b6de0ce93050f2432cf353d8839fdb663d3 |
| Evaluation manifest | e96dc289d50ba612397c0bf33f818d16a35a57d4bc415d914b1cfd02996a2e00 |
| Raw evaluation ledger | 09c0b2085411749bd4c90f3b6cbdf64384a912d6050a529b4acee4658a31cd27 |
| Compressed ledger | c80596b67988cb9b39bd4f09ba9078b446a8d212e4ff3c8bd717769cb093c27f |
| D2 notebook (205,140 bytes) | 526a2457ade88724c677f7d207efb65693def134d29217bc44d1979da5c55e5a |

Actor14→32→32→2 ReLU Gaussian location, independent state-constant scale2 smooth log bounds .05–1 init.3; deterministic component clip. Censored normal interior density and exact boundary CDF masses; stable LogPhi. IQL twinQ16→64→64→1,V14→64→64→1; V expectile.8 min targetQ, actor weights exp(min(3A,ln100)), no normalization, critic targets r+.99(1−terminated)*updated V(next) (timeout bootstrap), sum MSE twin, Polyak.005. Order V→actor→Q→target. Paired actor seeds0/1/2 and row PCG64(48200+seed), Q/V48300+seed. Adam .0003 betas.9,.999 eps1e−8,batch128 replacement,5000 updates each, no extra norm, CPU1, train only, fixed endpoint. Diagnostics initial/every500 on both partitions and nonempty behavior×phase strata; validation not selection. Six fits exactly BC0/IQL0/BC1/IQL1/BC2/IQL2,30k minibatches3.84m draws,60k Adam steps (15k BC actor,15k each IQL actor/V/Q). Optimizer78.46s, harness86.71s. No env during fitting,162 zero trap counters. C2 all checkpoint binaries portable. See set.json for exact per-file hashes; no need repeat table from actual evidence. BC files28,047 bytes each, IQL284,639 each. C2 verifier checked finite objectives/gradients/params during fitting; ephemeral gradients not archived. Independent coordinator verified all28 inventoried artifacts,6 binaries,paired receipts and1188 diagnostic groups, not independently replayed torch/PCG64.

Initial NLL train3.949,val3.997; RMSE .638/.641, scale.3/.3. Endpoint BC train/val NLL.640/.680 RMSE.336/.342 scale.370/.305; IQL .655/.703 RMSE.339/.346 scale.369/.302; val saturation2.86/3.25%. IQL ESS train98.8437% val97.9509%, med weight.981/.979, cap0, mean seed-max2.397/2.771. True return [−1,1], target Q min train−1.648516,val−1.387479; finite approximation error, not proof Bellman bug. Greedy pre/flight val RMSE BC.116/.276 IQL.109/.346, rush.141/.448 vs.136/.510. Weak aggregate weights not necessarily state-local uniform; no causal claim. These motivate A29–A33.

D1 single eval9000 encounters,368861 steps39.464s, exactly six policies ×1500 same M3 banks, zero extra encounters/truncs/misses/training. Primary IQL−BC IID difference paired seeds.

| Policy | Direct% | Drib% | IID% | Adaptive% | IID G/S/I |
|---|---:|---:|---:|---:|---|
| BC0 |56.6|49.2|52.9|6.2|471/501/28|
| BC1 |70.8|62|66.4|19.4|336/594/70|
| BC2 |60|51.4|55.7|10.6|443/536/21|
| IQL0 |42.2|46|44.1|.4|559/439/2|
| IQL1 |74.6|66.6|70.6|24.6|294/600/106|
| IQL2 |55.6|49|52.3|10.8|477/475/48|

Mean IID BC58.33 SD7.12pp, IQL55.67 SD13.57; adaptive BC12.07 SD6.72, IQL11.93 SD12.14. Paired IID−8.8,+4.2,−3.4 pp mean−2.67 SD6.53 conditional scenario CI[−4.24,−1.10]; direct−5.0 [−7.12,−2.88], drib−.33 [−2.65,1.99], adaptive−.13 [−1.47,1.20]. Not general algorithm ranking/equivalence. IQL +12.33 I and −39 saves per1000 vs BC, net−26.67 prevention; seed heterogeneity. All6 offline I in IID vs PPO none; demonstrations plausible aid, no causal equal-information comparison. Mixture expected per-encounter .4 greedy+.2 rush+.2 angle+.2 random same-ID outcomes62.68% IID/22.24% adaptive; both offline means below, seed1 each above on IID. Seed1 best SAC/BC/IQL, BC/IQL paired init/stream confounded, SAC different architecture/streams; not magic seed. Source results/m4_final/outcomes.csv and paired.csv for all adaptive counts, conditional save, return, uncertainty. Coordinator independently authenticated both raw ledgers25,500 rows, witness,68 outcome rows,208 paired contrasts,8 seed summaries,6 gaps,4 mixture rows, all24 forbidden counters zero. No simulator replay. D2 executed 9 markdown/8 code,3 PNG figures,2.82s reported fresh Python kernel, authenticated31 payloads; inspected all cells/figures and actual byte digest; no independent Python execution. Phase B source/likelihood/expectile math independently reviewed; synthetic fit4×100 and 8 smoke episodes/276 rows, traps all zero; 111pass33skip1warning reported, skips intentional. Phase B verifier rerun prior C1 and closure; no repeated smoke. Complete accepted M4 evidence [results/m4_preflight](https://github.com/assortedsphinx6/football-1v1-rl/tree/27527610ce9f31cf62d5ba95ccd2f526e74a1114/results/m4_preflight), [dataset](https://github.com/assortedsphinx6/football-1v1-rl/tree/27527610ce9f31cf62d5ba95ccd2f526e74a1114/results/m4_dataset), [fits](https://github.com/assortedsphinx6/football-1v1-rl/tree/27527610ce9f31cf62d5ba95ccd2f526e74a1114/results/m4_fits), [final](https://github.com/assortedsphinx6/football-1v1-rl/tree/27527610ce9f31cf62d5ba95ccd2f526e74a1114/results/m4_final).

## 6. Recovery and original local artifacts

Root on owner's Mac `/Users/assortedsphinx/Desktop/1V1 Football/`. Primary `football-1v1-rl`, M3 sibling `football-1v1-rl-m3`; inspect both read-only, don't switch primary. Original online artifacts `artifacts/m3-official-v1/official-01/`; final-01/episodes.csv + evaluation.json; 24 consolidated ignored artifacts,227 original paths preserved. Original offline `artifacts/m4-mixed-paired-v1/dataset-01/`, `official-fits-01/{bc-s0,iql-s0,bc-s1,iql-s1,bc-s2,iql-s2}/`, `final-01/`; smoke synthetic under artifacts/m4-phase-b. Online original checkpoint binaries not published, M4 dataset and checkpoints published. Verify actual local paths/inventories; no assumption all replay/early checkpoints exist.

| Archive relative to root | Bytes | SHA-256 | Verified restoration as reported |
|---|---:|---|---|
| backups/20261204T062157Z/football-evidence.zip |50342726|001fe10965eee58025686246abc22b6098663814104899952a9ac07691e570c5|582 original paths,371 unique payloads,376 ZIP members, all source/extract match|
| backups/20261204T190605Z/m4-supplement.zip |844523|e9596623964a332f65dfdfd167562f5314032cab08e4644db636f3dea2024bb0|37 files matched|
| backups/20261204T232747Z/m4-completion.zip |2886920|a89de94e9f026fcbfcffc4705b10ec20c5c7a929948c1ce86afade5667deb348|70 members,65 unique payloads,97 restored paths (33 runtime,57 published,4 status,3 local packaging)|

Restore directories retained; verification.json in latter supplements, tree-inventory.json in completion folder. No missing expected artifacts reported; all three required for full historical restore. Coordinator cannot access Mac or independently verify archive bytes. Do not repeat backups or overwrite. Existing historical-development.png in first timestamp folder, no new trajectory simulations authorized. Recover historical diagnostic ZIP from actual backup inventory (A34); if missing, report. Raw calibration downloads and private course material excluded. Preserve failed runs and logs.

## 7. Independent research and parallel workstreams

Independent online failure and strategic reports from December4:
- [Strategic interaction research](https://chatgpt.com/share/6b1300e0-b848-83ea-921b-4e761122c5c7) and [online RL failure audit](https://chatgpt.com/share/6b1300eb-580c-83e9-a0e4-2af73e4c01de), plus independent deception addendum. Share links may require owner access; key results already in register. Coordinator source crosschecked, not all report computations/primary literature independently reproduced. See Coordinator01 §9 for earlier independent PPO report. Preserve literature distinctions: SAC original reward/entropy scale, Björck continuous-control instability, Nikishin primacy bias, Matheron DDPG deadlock (not proof for PPO/SAC), Raffin coherent exploration, Mania simple policies, Agarwal small-run statistical uncertainty, Cobbe generalization, GRF/robot goalkeeper/1v1 literature different tasks/budgets. Gate A must verify primary sources and actual applicability; exact synchronized SAC collapse not established common.
- Strategic analysis: initial central pursuit illustrative capture1.89s, release at depths12/10/8 yields times1.25/1.75/2.25 only last contact; static centered goal coverage C=min(1,DR/(W sqrt(s²−R²))) with valid geometry; reaction-time tradeoffs. Adaptive unreachable example goalkeeper(23.5,0) rest, ball(15,0), aim(25,3.4), speed25, static clearance2.74 > reachable displacement.9+reach.7 over nine steps (illustrative bound, not empirical prevalence). Gamma earlier positive vs later negative nuance. Reactive Release v1 proposed then deferred: causal .5s keeper forecast within14m, threat or positive clearance advantage>.07, mandatory release unchanged. Preserve as alternative not combined with feint.
- **Mohzak** calibration complete; attribution/intro assets unconfirmed. Reactive feint Gate A design only, independent worktree pinned M3 commit, [full handoff](mohzak_reactive_feint_handoff.md) originally published `92f7efa2c8df764c4b4e1abcc93a21798a3af311`. Branch `research-mohzak-reactive-feint-v1`, living `results/reactive_feint_v1/REACTIVE_FEINT_HANDOFF.md`. Bait heading ±.35, rate min(1.5,8/vA), one conditional reversal, same release/aim/shot/obs/actions/rewards; seeded sign. Audit .65s eligibility vs .7–.79s full maneuver, weak lateral commitment threshold, timeout and state checks, shared source seam. Five attacker ablations A0 straight/A1 genuine continuation/A2 timed/A3 reactive cut no bait/A4 commitment-conditioned, six keepers inc cautious pursuit. Proposed fresh200×5×6=6000 then conditional400×5×6=12000, activation and cross-zero gates, matched aim, no training. Not approved to implement/run. If already cloned, clean status, fetch, git switch -c branch exact M3 SHA; use worktree if unfinished changes. No current delivery received in this conversation. Do not duplicate his work.
- **Konark** busy, requested independent read-only AI-assisted review of code/results/methodology using [QA handoff](https://github.com/assortedsphinx6/football-1v1-rl/blob/615b96c9e4b75461eeb52b90728ebf2f0b1f9fe7/docs/handoffs/konark_qa_handoff.md). Latest message supersedes old full reproduction directions: no reruns, implementation, slides, simply share findings. Nonblocking unless actual material issue. Not confirmed complete. No claim message was sent by ChatGPT.
- **Harley** unavailable earlier; offline readiness superseded by M4 actual completion, independent Harley check not received. Intro/reference diagrams, bibliography and visuals absorbed by coordinator/owner; archived handoff original bytes. Still participates in presentation. No need wait or assign duplicate task.
- Documentation branch previous changes archived two handoffs (Harley, M3 preflight) with original bytes, added index, feint and research register. No scientific changes. Main links pinned older register; use newest transition index in same revision. Keep teammate branches untouched. No merge.

## 8. Presentation and active research strategy

Presentation deadline Dec7 3PM, intended freeze Dec5 and rehearsal Dec6 (targets, not promises). Core research already valid without successful extension. User wants meaningful mechanisms investigated before delivery, not mere literature speculation. Start deck from verified results while experiments proceed independently. All four members speak; exact speaker assignments/slides not yet finalized. Keep 10min substantive: original vs enhanced mathematical problem, calibration caveats, PPO/SAC learning curves and sample/compute difference, emergence of interception and held-out adaptive collapse, BC/IQL mixed-quality dataset and paired results, conclusions/limitations/follow-up. Prefer informative editable figures and short evidence-based narrative, not flashy gameplay. Historical replay only if clearly labeled, no fabricated trajectories. Official figures from notebooks02/03/04/05; reference schematic 25×24, strict goal, release depth longitudinal not radial, 14 fields, vdesired4.5a/max(1,||a||), collision and sparse reward. Show actual pre-shot vs save decomposition; no claim RL outperforms rush; no universal algorithm ranking or proved collapse cause. Distinguish capacity probe from BC; three seeds, one dataset, same bank known before M4, strong heuristic prior, physical reach sensitivity. Verify primary papers, StatsBomb/Metrica terms/logo, reference license/attribution. Cite IITK, Schulman2017, Haarnoja2018, Kostrikov2021/22, course BC, SB3/Gymnasium, calibration datasets. Private course material not redistributed. No deck yet confirmed; build separately. Extra research findings optional based on validated evidence and time; no obligation to finish all backlog by Monday, but record every disposition.

A01–A04 complete. A05 Gate A proposed High, A06–A14 and A19–A24 etc as register; A27 presentation essential; A28 synthesis; A29–A33 offline issues; A34 historical archive authentication before new probes. All H1–H15 tracked. Proposed Gate B static diagnostics (High; Medium if straightforward approved execution), Gate C fixed-policy tests High, Gate D targeted training High/Extra High depending actual complexity, Gate E independent synthesis High. Candidate initial-temperature 3+3×40960=245760 and PPO one-factor 3+3×102400=614400 proposed, NOT approved. Do not begin both automatically. Existing M2 negative/control evidence first. Later design must specify exact source, intervention, primary estimand, paired seeds/fresh banks, compute, stop, reproducibility and actual verification. Reserve data once, no repeats/retuning.

## 9. Verification boundary and transition acceptance

Coordinator02 verified Git trees, exact published bytes, gzip/NPZ CRC/SHA, episode identities, terminal witness, arithmetic, diagnostics and notebook saved outputs as recorded above and in prior review reports; local runtime tests, original checkpoint reload and archive restore are Codex-reported with committed or local receipts, not independently rerun by coordinator. Some past independent-report details/primary literature not re-opened in full; Coordinator01 document explicitly records partial historical recovery. No actual access to owner Mac. No claims about unseen teammate branches or results. The successor should authenticate live repo and inspect sources on demand, not re-execute closed science. The expanded register, not memory, governs all unresolved items. This handoff is a current snapshot, not a replacement for scope/governance or a new run authorization.

Decisions made: use integrated main instead of old M3 base for new learning audit, keeping Mohzak separate at M3; archive the original retirement record unmodified; append historical crosswalk and A34 rather than duplicate TODO; keep docs branch separate; supersede pending Gate A prompt's register pointer and action count with latest handoff revision at submission. All scientific baseline unchanged. Owner must confirm successor understanding then retire old conversations (rename, do not delete). Successor must report exact baseline/heads, milestones, numerical findings, relevant historical corrections, preserved artifacts, active workstreams, pending Gate A and no authorized experiments. Then receive future handoffs and make checkpoint-specific prompts.

## Appendix A — Pending Gate A prompt (previously prepared in Coordinator 02)

The following is the original prepared Gate A prompt, retained for continuity. **Submission amendment:** before sending, replace its old register reference with the latest pinned transition commit, read both retirement records, and include A34 archive recovery. Later dated status supersedes earlier references. Do not treat the printed prompt as submitted or authorization until owner actually sends it. Recommended effort **High**, new Codex conversation, isolated worktree. No simulator/gradient/training execution.

# The Art of the Finish — Comprehensive Failure-Mode Investigation
## Gate A: Evidence Audit, Literature Review and Experimental Prioritization

Act as an independent graduate-level reinforcement learning researcher specializing in continuous control, optimization, offline RL and adversarial decision-making.

The original M0–M4 research program is complete, accepted, integrated and preserved.

The owner now wants a rigorous investigation of all plausible failure mechanisms rather than presenting speculative explanations for the observed results.

The goal is not to manufacture favorable RL performance. The goal is to establish what happened, why it may have happened, what the existing evidence resolves, and which controlled experiments can discriminate between the remaining explanations.

By submitting this prompt, the owner authorizes Gate A only.

## 1. Authoritative sources

Repository:
`assortedsphinx6/football-1v1-rl`

Current integrated main:
`1c82861d5062ea5e2f39d749b05f37de68e16413`

Frozen M0–M4 scientific checkpoint:
`27527610ce9f31cf62d5ba95ccd2f526e74a1114`

Frozen M3 checkpoint:
`615b96c9e4b75461eeb52b90728ebf2f0b1f9fe7`

Read the complete consolidated research register:

https://github.com/assortedsphinx6/football-1v1-rl/blob/afcdc52669d4a47c05f938c8c381318adcbd15db/docs/handoffs/m3_failure_mode_investigation.md

Documentation commit:
`afcdc52669d4a47c05f938c8c381318adcbd15db`

This contains H1–H15 and A01–A33, including previous independent research, empirical calibration, historical diagnostics, environment extensions, delegated investigations and new offline RL concerns.

Read the entire document, including its December 4 M4 update. Later dated status information supersedes its earlier pending-M4 descriptions.

The present prompt supersedes the earlier proposed M3-only worktree base. Use integrated main so the investigation can cover both online and offline RL.

Read the current AGENTS.md, PROJECT_SCOPE.md, TODO.md, README.md and relevant research notes.

## 2. Workspace isolation

Create a separate clean Git worktree and branch:

`research-m3-failure-modes-v1`

Base it on the exact integrated main commit above.

Suggested worktree location:

`/Users/assortedsphinx/Desktop/1V1 Football/football-1v1-rl-failure-modes`

Verify that the directory and branch do not already contain conflicting work.

Do not switch, alter or delete the primary checkout.

The primary and existing M3 sibling checkouts contain valuable original local artifacts. Inspect these read-only where necessary.

Use the existing tested dependencies. Do not install additional packages or change global Python.

## 3. Evidence preservation and inventory

Authenticate the integrated scientific baseline.

Inventory the actual available historical evidence, including:

- Official M3 training manifests and complete ledgers.
- Official M3 final evaluation.
- Historical M2 pilots and diagnostic experiments.
- Capacity, action-distribution, symmetry and GAE probes.
- Reward shaping and optimization sandbox experiments.
- Original online policy checkpoints.
- Available intermediate policy checkpoints.
- Available optimizer and replay-buffer states.
- Historical recorded trajectories and development evidence.
- Calibration notebook, manifest and sensitivity results.
- Frozen M4 demonstration dataset.
- All six offline checkpoint binaries and optimizer states.
- Offline fitting diagnostics.
- Complete M4 final evaluation.
- Official notebooks 00–05.

Inspect the existing backup inventories and restoration receipts:

`backups/20261204T062157Z/`

`backups/20261204T190605Z/`

`backups/20261204T232747Z/`

Distinguish evidence that actually exists from evidence that would require a new experiment.

Do not assume that intermediate checkpoints, gradient histories, replay buffers or full trajectories were preserved.

Do not overwrite, extract over or otherwise modify original artifacts.

## 4. Complete hypothesis audit

Review every investigation category H1–H15 and every action item A01–A33.

Do not omit low-priority hypotheses merely because they may not be executed before the presentation.

For each hypothesis provide:

1. Precise statement.
2. Existing supporting evidence.
3. Existing contradictory evidence.
4. Relevant source-code locations.
5. Relevant mathematical or algorithmic mechanism.
6. Relevant primary research literature.
7. Alternative explanations.
8. Whether additional evidence is necessary.
9. Smallest discriminating test.
10. Expected observations under competing explanations.
11. Explicit falsification criteria.
12. Priority, estimated resource requirements and dependencies.
13. Current disposition.

Use dispositions such as:

- Established finding.
- Confirmed implementation issue.
- Established modeling limitation.
- Supported but not causally established.
- Weakened by existing evidence.
- Unresolved.
- Deferred with reason.

Do not equate an unresolved hypothesis with a defect.

## 5. Particular priorities

### SAC early collapse

Reconcile the exact all-seed development decline and recovery.

Investigate:

- Initial deterministic policy behavior.
- Automatic temperature adaptation.
- Actual squashed-action entropy conventions.
- Reward scale.
- Critic target magnitude.
- Actor and critic optimization.
- Early experience distribution.
- Primacy bias.
- Stochastic versus deterministic evaluation.
- Temporal exploration coherence.

Inspect the pinned SB3 implementation and our actual integration.

Check the approximate log-temperature calculation described in H1. Distinguish analytically expected temperature adjustment from evidence that it caused the performance collapse.

### PPO strategy-discovery failure

Review all historical PPO variants, including cases where interception occurred.

Investigate:

- Action distribution correctness.
- Temporal exploration.
- Physical actuator projection.
- Policy update sizes.
- Clipping and KL.
- Critic accuracy.
- GAE.
- Advantage normalization.
- Gradient contributions.
- Reward delay.
- Representation.
- Partial observability.
- Training budget.

Reconcile the historical capacity and GAE evidence before proposing new experiments.

Do not repeat diagnostics already adequately performed.

### SAC seed variability

Investigate why seed 1 repeatedly acquired proactive interception while the other seeds did not accumulate comparable training interceptions.

Distinguish:

- Policy initialization.
- Scenario stream.
- First successful experiences.
- Replay retention.
- Critic and actor optimization.
- Shorter episodes and resulting differences in scenario exposure.
- Learned strategic behavior versus outcome correlation.

SAC seed 2 intercepted in final evaluation despite zero recorded training interceptions. Preserve this contradictory evidence.

### BC and IQL

Investigate the new M4 findings:

- IQL did not consistently outperform BC.
- Training and validation ESS fractions remained near 100%.
- Advantage weights exhibited relatively weak aggregate differentiation.
- Target-Q estimates violated the feasible external return bounds.
- All six offline policies intercepted before release.
- IQL averaged more interceptions but fewer saves than BC.
- Both methods underperformed the expected demonstrator mixture on average.
- Seed 1 performed best across SAC, BC and IQL.

Investigate competing explanations involving dataset coverage, conflicting behavior actions, phase imbalance, trajectory-length weighting, state-local advantage discrimination, critic approximation, covariate shift and initialization.

Do not infer that near-uniform aggregate weights imply identical policies.

Do not assume that out-of-bound neural Q estimates establish a Bellman target bug.

### Environment and calibration

Review all calibration limitations and historical sensitivity results.

Investigate the structural advantage of pursuit, reaction-time trade-offs, contact reach, shot timing, keeper constraints, reset geometry, partial observability and physical reachability.

Preserve the complete deferred mechanics backlog.

Mohzak is independently investigating reactive feinting. Do not duplicate his implementation or initiate his experiments.

Identify how his future findings could inform the broader analysis.

### Implementation correctness

Audit the actual source for overlooked implementation defects.

Review terminal and truncation handling, physics ordering, observation/action semantics, reward definitions, stochastic-policy likelihoods, replay targets, evaluation isolation, seed management, checkpoint authentication and statistical estimands.

Escalate any confirmed material defect with exact evidence and an impact assessment.

Do not silently correct the original implementation.

## 6. Primary literature review

Investigate relevant academic research, not merely generic explanations.

Include:

- Original PPO, SAC and IQL papers.
- Continuous-control learning instability.
- Early-training collapse and seed variability.
- Automatic entropy adaptation and reward scaling.
- Sparse reward exploration.
- Temporally coherent exploration.
- Replay and primacy bias.
- Policy optimization implementation sensitivity.
- Offline RL with mixed-quality demonstrations.
- IQL versus behavioral cloning.
- Strong heuristic and analytical baselines.
- Generalization under opponent distribution shift.
- Comparable goalkeeper and 1v1 football research.

Read primary sources wherever accessible.

For each paper distinguish the actual experimental task, algorithms, budgets, failure modes, diagnosed causes, interventions and applicability to our environment.

Specifically address whether our observed failures are documented in comparable studies, and whether those studies successfully isolated causal mechanisms.

Do not claim our precise synchronized SAC collapse is common unless the evidence supports it.

Record inaccessible papers and literature limitations rather than inventing citations or results.

Consult the actual course materials if locally available. Keep those materials private.

## 7. Experimental prioritization

Prepare a proposed Gate B static-checkpoint diagnostic plan.

Specify exact checkpoint identities, input data, calculations, metrics, outputs, resource requirements and acceptance criteria.

Separate:

- Analyses possible using existing saved records.
- Static neural-network inference and gradient probes requiring later authorization.
- Fixed-policy simulator diagnostics requiring later authorization.
- New learning interventions requiring later authorization.
- Environment modifications requiring separate scientific approval.

Propose Gate C and D experiments only where existing evidence and identified mechanisms justify them.

Prioritize high-information, low-cost tests.

For every proposed experiment, identify a control, a single primary intervention, matched seeds or scenarios, a fresh evaluation-bank strategy, a primary estimand and a falsifiable hypothesis.

Do not use already revealed final-bank results for tuning.

Preserve lower-priority experiments in the research backlog.

## 8. Deliverable

Maintain one comprehensive living investigation report:

`results/m3_failure_modes/HANDOFF.md`

The report must include:

- Executive summary.
- Authenticated source and artifact inventory.
- Complete H1–H15 disposition matrix.
- Complete A01–A33 action status.
- Actual source-code findings.
- Reconciled existing numerical evidence.
- Literature review with verifiable references.
- Confirmed issues versus untested explanations.
- Ranked candidate diagnostic experiments.
- Exact proposed Gate B protocol.
- Conditional Gate C/D proposals.
- Outstanding evidence and limitations.
- Explicit GO/NO-GO recommendation for the next gate.

Publish the report on the separate research branch.

Verify its remote commit and changed-file inventory.

Do not merge into main or modify the existing research register on its documentation branch.

## 9. Hard restrictions

Gate A authorizes source inspection, artifact inspection, literature research, mathematical reasoning, read-only numerical analysis of saved records and documentation.

It does not authorize:

- Simulator construction, reset or step.
- Policy rollouts.
- Checkpoint deployment.
- New gradient or optimizer experiments.
- New training or offline fitting.
- Demonstration collection.
- Reserved-bank or development-bank evaluation.
- Scientific source modifications.
- Environment changes.
- Hyperparameter tuning.
- New scientific dependencies.
- Governance edits.
- Main integration.
- Modification of teammate branches.
- Destructive cleanup.

If an important conclusion cannot be established within Gate A, identify the missing evidence and propose the exact next test.

Stop after the Gate A handoff for independent Master Coordinator review.
