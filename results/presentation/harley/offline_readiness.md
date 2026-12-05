# M4 offline RL readiness package: BC and IQL

**Owner:** Harley · **Branch:** `presentation-harley-assets` · **Prepared:** December 5, 2026
**Contract:** PROJECT_SCOPE.md v3.1 §5 E3 · AGENTS.md · TODO.md M4 · Harley handoff, "Additional technical priority"

## 0. Status and boundary

This is a review document. It implements, generates, trains and evaluates nothing, and it changes no shared file.

**Timing.** The assignment asked for this package before the December 4 feasibility gate. M4 has since been executed and accepted. That run produced:
- the frozen dataset `m4-mixed-paired-v1`: 300 episodes, 11,433 rows;
- six fits of 5,000 updates each;
- a final evaluation and an executed `04_offline_learning.ipynb` (README, *Scientific baseline · December 4*).

So this package does what the handoff asks against the **as-built** pipeline:
- (a) It maps the scope contract to the concrete interfaces.
- (b) It writes the equations and pseudocode exactly as the code implements them.
- (c) It specifies hand-computable fixtures.
- (d) It lists acceptance checks.

Each check is marked as covered by an existing test, satisfied by recorded evidence, or still open. That makes the package usable for the presentation and Q&A, for the coordinator's audit, and as the template for any separately approved future offline run.

**Sources read, from text you pasted from `main`:**
- `src/football_rl/env.py`, `evaluation.py`, `opponents.py`, `offline_data.py`, `offline_collect.py`, `offline_learning.py`;
- `configs/m4_offline.json`;
- `results/m4_dataset/verification.md` and `coverage.csv`;
- `tests/test_offline_data.py`, `test_offline_learning.py`, `test_env.py`, `test_m2.py`;
- PROJECT_SCOPE.md, TODO.md, README.md, AGENTS.md and docs/REPLICATION_AUDIT.md.

**Not read:**
- `training.py` (only `keeper_factories` is referenced), `ppo_actions.py` and `geometry.py`;
- `results/m4_final/`, the `m4_preflight/` receipts (I read `verify.py` only) and `m4_fits/` apart from the BC seed 0 `run.json`;
- `04_offline_learning.ipynb`.

I ran nothing against the repository.

---

## 1. Interface map: what the offline pipeline reuses

| Need (scope E3) | Concrete interface on `main` | Notes |
|---|---|---|
| Scenario identity, opponent family, train-only IDs | `opponents.BANKS["train"] = range(1_000_000, 901_000_000)`; `bank_opponent`: ID parity → `direct` (even) / `dribbling` (odd) | `validate` enforces `scenario_id % 2 == opponent`, and that every ID is in the train bank |
| One encounter | `FootballEnv(config, bank="train").reset(options={"scenario_id": sid})`, then `step(action) → obs, reward, terminated, truncated, info` | `info` carries `scenario_id`, `opponent_id`, `steps`, `outcome`, `base_reward`, `shot`, `time` and `bank`; on terminal steps also `event_fraction`, `ball_x/y` and `keeper_distance` |
| Behavior policies | `training.keeper_factories(pitch, seed)[name](sid)`, which wraps `evaluation.greedy`, `positioning_keeper(c, "rush"/"angle")` and `random_keeper(seed, sid)` | Same observation-only actuator as learners. Random keeper is seeded per (seed, ID): `SeedSequence([48102, sid])` |
| Pitch | `configs/m3_official.json["pitch"]`, SHA-256 pinned in the offline config (`ad054ab6…`) | No additional observation normalization (`additional_normalization: false`); observations are already scaled by fixed physical constants |
| Schema, validation, coverage, freeze, load | `offline_data.SCHEMA / validate / coverage / freeze / load_frozen` | `load_frozen` makes arrays read-only and checks manifest, file, array and partition hashes |
| Collection | `offline_collect.collect(output, mode)` | Writes `inventory.json` (exclusions), `plan.json`, `completed.jsonl`, then freezes; refuses official collection without `--authorize-official-collection` |
| Fitting | `offline_learning.fit(dataset, manifest_sha256, output, method, seed, kind)` | Takes arrays only. It has no env argument and calls no env; asserted at runtime by the Phase B verifier (§6 F13) |
| Post-training evaluation | `evaluation.evaluate(config, ids, policy_factory, bank=…)` + `summarize` | Same E2 metrics as M3. Reserved banks need separate owner authorization |

**Integration issues found in the as-built code:**

- **The import chain loads the environment.** `football_rl/__init__.py` imports `env`. Importing `offline_learning` therefore loads `FootballEnv` even though `fit` never uses it. A "zero interaction" claim must therefore rest on a runtime guard, not on import structure. The Phase B verifier (`results/m4_preflight/verify.py synthetic`) provides one (§6 F13).
- **The cell named "extra" means greedy only.** `schedule` gives an `extra/*` cell behavior index 0 only, which is greedy. The extra 60 IDs are therefore greedy-only by construction, not a free choice; any future config must keep `BEHAVIORS[0]` = greedy or change this code.
- **Exclusions depend on the machine.** `collect` refuses any ID outside the train bank or inside the exclusion inventory. The inventory scans `results/` and `artifacts/` of the primary checkout and of a sibling `football-1v1-rl-m3` checkout, plus named diagnostic archives. A collection on another machine would produce a different exclusion set unless it uses the frozen snapshot `results/m4_preflight/excluded_ids.json.gz` (20,366 IDs).

---

## 2. Action and observation semantics (no silent assumptions)

Six different "actions" exist. Only one is stored.

| Quantity | Definition | Where it lives | Stored? |
|---|---|---|---|
| Latent draw u | u ~ 𝒩(μ_θ(s), σ²) per component | BC/IQL actor (sampling only; not used at deployment) | No |
| Deterministic actor output | clip(μ_θ(s), −1, 1) | `Actor.forward`; the deployed BC/IQL policy | No |
| **Submitted Box action a** | float32 (2,) passed to `env.step`, checked by `action_space.contains` before stepping | Behavior policy output | **Yes, the `action` column** |
| Radially normalized command g(a) | clip(a, −1, 1) / max(1, ‖clip(a)‖₂) | `env.bounded_action` | No; recomputable |
| Target velocity | 4.5 · g(a) m/s | `project_motion` | No |
| Realized velocity | v + Δ / max(1, ‖Δ‖ / (8·dt)), with Δ = 4.5·g(a) − v; then position clip and zeroing of outward velocity at a blocked wall | `project_motion` | Only indirectly, in obs[6:8] of `next_obs` |

**What the data actually contain** (coverage.csv): heuristic keepers mostly emit unit-length or shorter vectors. Exactly one training x-component equals −1, and none equals +1. Median x command is −0.919 in train and −0.917 in validation, so behaviors predominantly move away from the goal toward the ball.

**Terminal `next_obs`.** On a terminal step the environment records positions **at the event**, not at the end of the step. The keeper velocity component is `keeper_delta / dt` when the event fraction u < 1. Interceptions keep phase 0 (`validate` enforces this).

**Truncation.** A truncated row has `next_obs[13] == 1.0` (elapsed time / horizon) and reward 0. `validate` rejects a truncated row whose final observation is not exactly at the horizon. In the official dataset, truncations = 0.

---

## 3. Dataset design (as frozen in `m4-mixed-paired-v1`)

### 3.1 Schema (`offline_data.SCHEMA`, schema_version 1)

| Field | dtype | shape | Meaning |
|---|---|---|---|
| `obs` | float32 | (14,) | pre-step observation |
| `action` | float32 | (2,) | submitted Box action |
| `next_obs` | float32 | (14,) | post-step (or event-time) observation |
| `reward` | float32 | () | base sparse reward |
| `terminated` | bool | () | goal, save, interception or miss |
| `truncated` | bool | () | horizon reached unresolved |
| `episode` | int32 | () | contiguous 0..N−1 |
| `step` | int32 | () | 0..len−1 within episode |
| `scenario_id` | int64 | () | train-bank ID (provenance only, never an input) |
| `behavior` | uint8 | () | 0 greedy, 1 rush, 2 angle, 3 random |
| `opponent` | uint8 | () | 0 direct, 1 dribbling |
| `split` | uint8 | () | 0 train, 1 validation, 2 smoke |
| `outcome` | uint8 | () | 0 ongoing, 1 goal, 2 save, 3 interception, 4 miss, 5 truncated |

### 3.2 Allocation

| Cell | IDs | Behaviors per ID | Episodes |
|---|---:|---|---:|
| common/direct | 30 | greedy, rush, angle, random | 120 |
| common/dribbling | 30 | greedy, rush, angle, random | 120 |
| extra/direct | 30 | greedy | 30 |
| extra/dribbling | 30 | greedy | 30 |
| **Total** | **120** | | **300** |

- **Seeds.** Scenario draws use PCG64 seed 48101, the random keeper uses 48102, and the split uses 48103. All behaviors on one ID share the initial observation and partition.
- **Split.** 24 of 30 IDs per cell go to train, giving **96 train IDs and 24 validation IDs** with zero overlap.
- **Shares.** Greedy holds 40% of episodes and rush, angle and random 20% each.

### 3.3 Realized content (from `coverage.csv`; development data, not evaluation)

| Train split | Episodes | Rows | Goals | Saves | Interceptions | Prevention |
|---|---:|---:|---:|---:|---:|---:|
| greedy | 96 | 3,483 | 24 | 51 | 21 | 75.0% |
| rush | 48 | 1,711 | 7 | 30 | 11 | 85.4% |
| angle | 48 | 1,969 | 18 | 30 | 0 | 62.5% |
| random | 48 | 2,082 | 37 | 11 | 0 | 22.9% |
| **all** | **240** | **9,245** | **86** | **122** | **32** | **64.2%** |

- **Validation:** 60 episodes and 2,188 rows; prevention 51.7%. It has zero direct-attacker interceptions.
- **Misses and truncations:** zero in both splits.
- **Coverage gates:** all passed. Positives/negatives were 80/40 (direct) and 74/46 (dribbling) against a minimum of 10. Flight rows were 594/661 against a minimum of 50. There were 32 training interceptions against a minimum of 10.
- **Collection time:** 6.327 s in total (verification.md).

### 3.4 Three separate interaction budgets

1. **Collection:** 11,433 environment steps, once, train bank only.
2. **Offline optimization:** zero environment steps.
3. **Post-training evaluation:** separately authorized, using M3's common banks.

---

## 4. Learners (as implemented; `configs/m4_offline.json["learning"]`)

**Shared settings:**
- **Networks:** actor 14 → 32 → 32 → 2 (ReLU); critics (16 → 64 → 64 → 1) × 2; value 14 → 64 → 64 → 1. PyTorch default initialization.
- **Optimizer:** Adam, lr 3·10⁻⁴, β (0.9, 0.999), ε 10⁻⁸, no weight decay.
- **Sampling:** batch 128, rows drawn uniformly with replacement from the train split.
- **Budget:** 5,000 updates per fit, fixed endpoint, CPU with one thread.
- **Seeds:** 0, 1 and 2. BC and IQL share initial actor weights per seed.

Total Adam steps = 3 × 5,000 (BC) + 3 × 5,000 × 3 optimizers (IQL) = **60,000**, matching README.

### 4.1 Actor likelihood: Gaussian censored at the Box faces

The scale is a learned state-independent vector:
σ = exp(log 0.05 + (log 1 − log 0.05) · sigmoid(ρ)), so σ ∈ [0.05, 1], initialized at 0.3.

Per component j:

  ℓ_j = log Φ((−1 − μ_j)/σ_j) if a_j = −1
  ℓ_j = log Φ((μ_j − 1)/σ_j) if a_j = +1
  ℓ_j = −½((a_j − μ_j)/σ_j)² − log σ_j − ½ log 2π otherwise

The log-likelihood is log π_θ(a | s) = Σ_j ℓ_j, computed in float64. A custom backward pass for log Φ keeps the tails finite.

This is the exact likelihood of "draw a Gaussian, then clip to the Box". Boundary actions therefore keep a finite, meaningful probability mass and are never replaced by an invalid tanh preimage. Actions outside [−1, 1] raise an error ("support"). In this dataset only one stored component lies on a face (§2), so in practice the atoms matter little.

**BC objective:** L_BC = −E_{(s,a)∼𝒟_train} [log π_θ(a | s)].

### 4.2 IQL (Kostrikov, Nair & Levine, ICLR 2022)

One update on batch (s, a, r, s′, terminated), in this order:

```text
q  ← min(Q̂₁(s,a), Q̂₂(s,a))                       # target critics, dataset action only, no grad
V-step:     minimize mean(|τ − 1[q − V(s) < 0]| · (q − V(s))²),     τ = 0.8
w  ← min(exp(β · (q − V(s))), 100)                 # uses the just-updated V; no grad; β = 3
actor-step: minimize −mean(w · log π(a|s))
y  ← r + γ · (1 − terminated) · V(s′)              # no grad; γ = 0.99; truncation still bootstraps
critic-step (joint Adam): minimize mean((Q₁(s,a) − y)²) + mean((Q₂(s,a) − y)²)
Q̂ᵢ ← Q̂ᵢ + 0.005 · (Qᵢ − Q̂ᵢ)                        # Polyak
```

**What makes this IQL and not "SAC on a frozen buffer":**
- Q is evaluated only at dataset actions; there are no actor-sampled actions anywhere.
- There is no entropy term.
- The actor maximizes a weighted behavior likelihood, not Q.
- The weight uses an expectile value, not a soft value.

The tested order and per-optimizer gradient isolation are covered by `test_update_gradient_isolation_query_actions_and_order`.

**Why these settings.** τ = 0.8 sits between the paper's locomotion value (0.7) and its sparse AntMaze value (0.9). β = 3 matches the paper's locomotion value. Because of the cap of 100, weights saturate once the advantage exceeds ln 100 / 3 ≈ 1.535. These were fixed before fitting; there was no sweep.

---

## 5. Pseudocode: offline fit (matches `offline_learning.fit`)

```text
load_frozen(dataset, manifest_sha)              # hashes, schema, read-only arrays
require official kind ⇒ seed ∈ {0,1,2}, plan/inventory hashes, validate(plan, excluded), coverage passes
rows ← indices with split == train ; require validation present, smoke absent
model ← Learner(method, seed) ; rng ← PCG64(48200 + seed)
log diagnostics at update 0 on train and validation, by behavior × phase
for k in 1..5000:
    idx ← rng.choice(rows, 128, replace=True) ; hash idx
    model.update(batch(idx))                      # BC: one actor step; IQL: §4.2
    every 500 updates: log diagnostics            # NLL, action RMSE, saturation, σ; IQL also Q/V ranges, weights, ESS, cap fraction
require Adam counters == 5000 for every optimizer
save checkpoint → reload → require identical actions on all rows and identical tensor hash
require dataset array hash unchanged after fitting
write diagnostics.json and run.json (hashes, counters, loop seconds)
```

---

## 6. Hand-computable fixtures

Machine-readable copy: [`offline_fixtures.json`](offline_fixtures.json). These are mathematical checks, not simulator results or training evidence. The status column says whether an existing test already covers each case.

**How the values were checked.** F1–F12 and F14 were reproduced by running the pure functions (`LogPhi`, `log_likelihood`, `expectile`, `weights`, `bellman`, `polyak`) copied verbatim from the pasted `offline_learning.py` into a scratch directory. This used PyTorch 2.15 on Linux, not the pinned 2.9.1. F3 and F14 were fitted with Adam, and both matched within 1e-6. F10's gradient was finite (−17.288). F13 is satisfied by the existing Phase B verifier, whose receipt I have not seen; I did not run it.

| ID | Check | Input | Expected | Existing coverage |
|---|---|---|---|---|
| F1 | Expectile, positive residual | τ = 0.8, u = q − v = +0.5 | 0.8 · 0.25 = **0.2** | Sign/weight covered at u = ±2 (`test_phase_a_arithmetic`: 3.2 / 0.8) |
| F2 | Expectile, negative residual | τ = 0.8, u = −0.5 | 0.2 · 0.25 = **0.05** | as above |
| F3 | Expectile **minimizer** (fitted V) | scalar V on {+1, −1}, equal weight | V* = 2τ − 1 = **0.6** (0.4 at τ = 0.7) | **Gap**: fit by gradient descent, tolerance 1e-4 |
| F4 | Twin-Q minimum | Q̂₁ = 0.4, Q̂₂ = 0.7 | **0.4** | covered |
| F5 | Goal terminal target | r = −1, terminated = T, V(s′) = 0.5 | **−1.0** | covered |
| F6 | Timeout bootstraps, true terminal does not | r = 0, terminated = F, truncated = T, V(s′) = 0.5 | **0.495** | Arithmetic covered; **gap**: an end-to-end batch from a frozen dataset with a timeout row should reach `bellman` with `terminated = False` |
| F7 | Advantage weight, clip | β = 3, cap 100; A = 0, 0.2, −0.5, 2.0 | **1, 1.822119, 0.223130, 100** (unclipped 403.43); saturation at A ≥ 1.535057 | A = 0 and A = 2 covered; **gap**: the interior values |
| F8 | Censored likelihood, atom | μ = 0, σ = 1, a = +1 | log Φ(−1) = **−1.841022** | covered |
| F9 | Censored likelihood, mixed | μ = (0.5, 0.5), σ = (0.3, 0.3), a = (+1, 0.2) | −3.040931 + (−0.214966) = **−3.255897** | **Gap** |
| F10 | Lower atom far from mean | μ = 0.5, σ = 0.3, a = −1 | **−15.064998**, with finite gradient | Tail behavior covered at \|μ\| = 10⁴ |
| F11 | Polyak | target 2, online 4, α = 0.005 | **2.01** | covered |
| F12 | Episode/group leakage | move one episode of scenario k to the other split | `validate` raises "group split/start" | covered |
| F13 | Offline env-call counter | patch `FootballEnv.__init__/reset/step` and `Scenario.from_id` to raise; run `fit(kind="synthetic")` for 100 updates | completes; **0** constructions and **0** steps | **Covered by Phase B** (`results/m4_preflight/verify.py synthetic`). It traps `FootballEnv.__init__/reset/step`, `Scenario.from_id`, `gym.make` and the `rollout`/`evaluate`/`train_run`/`profile` aliases in the shared modules. It runs BC and IQL twice each for 100 updates and requires zero trap calls; `synthetic.json` records `trap_calls`. `verify` then re-checks those receipts, the sampled row sequence and dataset immutability. Official fits use the same `fit` code path and also record `dataset_before == dataset_after` |
| F14 | IQL vs BC toy (one state, one terminal step) | equal counts of a = −0.5 (r = +1) and a = +0.5 (r = −1); exact Q; σ fixed | BC location → **0**. IQL: V = 0.6, A = (0.4, −1.6), w = (3.320117, 0.008230), location → **−0.497527** | **Gap**; also a good Q&A illustration |

F14 does not depend on τ. The two advantages always differ by 2, so the weight ratio is e^{2β}. The location moves toward the better action by the same amount at τ = 0.7, 0.8 and 0.9.

---

## 7. Acceptance and go/no-go checklist

| # | Criterion | Evidence | Status |
|---|---|---|---|
| 1 | M3 not sacrificed | M3 accepted Dec 4 before any M4 fit | Met |
| 2 | Frozen, hashed dataset; manifest, partition and file hashes | `load_frozen`; verification.md | Met |
| 3 | Train-bank only; disjoint from all prior IDs | 20,366-ID exclusion snapshot reconciled; `validate(excluded=…)` | Met, with the caveat recorded in verification.md: historical records holding only aggregate counts limit the guarantee |
| 4 | Episode- and scenario-grouped split; no leakage | 96 / 24 IDs, zero overlap; `validate` | Met |
| 5 | Submitted Box action recorded consistently | `collect` hashes submitted actions and re-checks the export | Met |
| 6 | Distinct terminal and truncation; timeout final observation | `validate`; zero truncations | Met |
| 7 | Normalization fit on train only | No additional normalization used; fixed physical scales | Met by design |
| 8 | Identical data and budget for BC and IQL | Same manifest, 5,000 updates, same seeds and initial actor | Met |
| 9 | Zero environment interactions during optimization | Phase B synthetic fits under env traps (`verify.py synthetic`, receipt `synthetic.json`, zero `trap_calls` required); official fits share the code path and record unchanged dataset hashes (for example BC seed 0: `dataset_before == dataset_after = 6639203c…`) | Met. The runtime guard was demonstrated on synthetic fits, not re-run on the six official fits; I have not seen `synthetic.json` itself |
| 10 | Coverage minimums | §3.3 | Met |
| 11 | Behavior-policy reference results recorded | coverage.csv by behavior × opponent | Met (development data) |
| 12 | Common post-hoc evaluation, same metrics as E2 | README table | Met |

**Runtime.** Collection took 6.327 s. Official BC seed 0 (`results/m4_fits/…/run.json`): 5,000 updates in 7.62 s of optimizer loop, and 8.32 s including diagnostics and checkpoint reload, on one CPU thread. All 11,433 reload actions matched. I have not seen the IQL and other-seed receipts; IQL does three optimizer steps per update, so expect roughly 3–4× longer, but read the receipts rather than this estimate.

**Dependencies.** No new dependencies: NumPy, PyTorch (`torch.special.log_ndtr`, `erfcx`) and the existing pins.

---

## 8. What BC vs IQL can teach here, and the limits

- **The question this answers.** On identical data, does reweighting demonstrations by an in-sample advantage beat plain imitation?
  - When greedy and rush are strong, BC can already recover much of their behavior.
  - IQL can only help if the data contain contrasting actions at similar states that a critic can rank. The paired design (four behaviors on 60 shared starts) was chosen for that.
- **Observed** (README, final evaluation):
  - IID mean prevention: BC 58.33%, IQL 55.67%. The IQL − BC difference was −2.67 pp (seed SD 6.53 pp; matched-scenario 95% interval [−4.24, −1.10] pp, conditional on the fixed policies).
  - Adaptive (held-out) prevention: 12.07% and 11.93%.
  - On this dataset IQL did not improve on BC, and both fall below rush and greedy.
- **Possible reasons.** These are hypotheses, none tested:
  - only 9,245 training rows, against the paper's ~10⁶-transition benchmarks;
  - hidden shot parameters, which make Q noisy for a given s (partial observability);
  - a sparse terminal reward over about 38 steps;
  - fixed τ and β with no tuning;
  - weight saturation at the cap.
- **Limitations of the data:**
  - These are synthetic heuristic demonstrations, not human data.
  - The data cover one mixture and one dataset.
  - There are only 120 distinct starts, and 24 validation IDs with zero direct interceptions.
  - The behaviors are deterministic except random, so there is limited action diversity at a given state.
  - Online and offline methods differ in data access and optimizer budget, so the online-vs-offline comparison is descriptive, not causal.

## References

See [`references.md`](references.md): Kostrikov et al. (IQL), Peng et al. (AWR), Pomerleau and Bain & Sammut (BC), Fu et al. (D4RL).
