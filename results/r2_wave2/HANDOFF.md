# R2 second-wave online learning closeout

**Carry demonstration-initialized transformed PPO into the final V1 retraining comparison.** Its 40,960-step endpoint cleared every registered criterion, with positive fresh interception and prevention gains in each of three matched pairs. Use the tested initialization dose, native B3 online recipe and deterministic evaluation. Keep the previously accepted demonstration-initialized SAC as the SAC candidate. These two hybrids have different historical budgets and populations. A relative algorithm ranking requires matched controls. [All numerical results](NUMERICAL.md) · [Sealed source a109dde](https://github.com/assortedsphinx6/football-1v1-rl/commit/a109dde447affe57011562c3dc05c3c6fe88ed00)

## Demonstration-initialized PPO passed

Each treated actor received 2,000 supervised updates of its transformed mean on minibatches of 128 from 5,194 eligible archived demonstration rows. Within each pair, initial critic and log-standard-deviation identities matched, and both native optimizers began with empty state. All six cells trained on the same native B3 contract for 40,960 steps. Each terminal fresh cell used 200 starts, and each adaptive cell used 100. Every interval below resamples paired physical starts, conditional on the three trained pairs.

| Seed | Fresh intercepted, control → demo | Fresh interception gain, pp [95%] | Fresh prevention gain, pp [95%] | Adaptive prevention gain, pp [95%] |
|---|---:|---:|---:|---:|
| 2102510000 | 0 → 45 | +22.5 [17.0, 28.5] | +53.5 [46.0, 61.0] | +39.0 [29.0, 49.0] |
| 2102510001 | 0 → 47 | +23.5 [17.5, 29.5] | +44.5 [36.5, 52.5] | +37.0 [28.0, 46.0] |
| 2102510002 | 0 → 41 | +20.5 [15.0, 26.5] | +49.0 [41.0, 57.0] | +36.0 [27.0, 45.0] |
| Equal-pair mean | 0 → 44.33 | **+22.17 [16.83, 27.67]** | **+49.00 [43.00, 55.00]** | **+37.33 [28.67, 46.00]** |

The fresh gain exceeded +5 pp, 3/3 pairs exceeded zero, and mean prevention exceeded its zero floor. Adaptive interception improved by +21.33 pp [13.67, 29.33]. On the repeated diagnostic bank, prefit alone intercepted 37 of 192 seed–start assignments at step zero. At the terminal checkpoint, the treated actors intercepted 44, including 34 of the original 37 and 10 outside the initial set. The middle pair retained six of its 13 initial contacts at 10,240 steps and all 13 at the endpoint. Controls had zero diagnostic interceptions at every checkpoint. The measured advantage includes immediate competence from demonstrations, transient losses and subsequent online learning. The screen establishes a hybrid result with extra supervised exposure. [Per-seed curves and adaptive outcomes](NUMERICAL.md) · [Primary decision and counts](evidence/r2-ppo/effects.json)

## Stochastic SAC prefit competence

On the same 64 new starts, archived SAC step-zero actors intercepted **23.96%** under deterministic deployment, **2.08%** under native sampling and **6.25%** under half latent standard deviation. Prevention was **79.17%, 26.39% and 33.85%**, respectively. Native sampling changed interception by −21.88 pp [−30.21, −13.72] versus the mean policy. Paired half-scale sampling recovered +4.17 pp [1.74, 6.94] over native. Each of the three actors deteriorated at native scale.

The analytical reachability test certified 19 feasible and 45 impossible starts. On the 19 feasible starts, opportunity utilization was 80.70%, 7.02% and 21.05% in the same order. Native sampling increased minimum swept separation by 1.764 m [1.593, 1.941], reduced actual approach speed from 3.634 to 2.434 m/s, and increased mean actual acceleration from 3.942 to 7.977 m/s². Longest sustained pursuit decreased by only 0.075 s. An actor can continue moving toward the ball yet lose the timing and alignment needed for contact. All physical summaries were independently reconstructed from the retained possession frames. These actors were frozen before online learning. The earlier R2a diagnostic loss after thaw therefore addresses a distinct mechanism. [Every actor, contrast, uncertainty interval and opportunity ID](evidence/r2-prefit/effects.json)

## Same-state SAC critic ranking

Seventy-one prefix attempts yielded 64 shared nonterminal states. SAC used the prespecified 48, split equally between possession and flight. For each state and model, we scored the native mean, Greedy, Rush and hold, using four paired stochastic continuations. The 864 unordered first-command comparisons contained zero projected duplicates and zero minimum-twin-Q ties. Hard external return tied on 757 comparisons. Native soft return tied on 18. Its entropy term begins at the first future policy decision, and every log density is archived.

| Criterion | Possession concordance | Flight concordance | All informative comparisons [95%] |
|---|---:|---:|---:|
| Hard discounted external return | 50/78 | 16/29 | 66/107 = 61.68% [48.15, 75.37] |
| Native soft continuation return | 259/432 | 218/414 | 477/846 = 56.38% [51.93, 60.87] |

Soft concordance by original SAC seed was 48.58%, 60.28% and 60.28%. The soft criterion broke many ties and agreed weakly with the frozen critics, especially in flight. Four coupled futures give noisy estimates of continuation value. The hard-return denominator is small and its interval spans 50%. The archive cannot identify historical critic primacy. Preserve the current critic recipe pending a prospective matched-learner intervention. [Command values, seed/phase estimates and informative denominators](NUMERICAL.md) · [64-state manifest for R5](evidence/joint-ranking/shared-prefix-manifest.json)

## Consumption and custody

| Scientific job | Actual allocation | Simulator transitions | R6 seconds | R6 cap |
|---|---|---:|---:|---:|
| Prefit inference | 1,344 complete encounters, zero updates | 55,588 | 14.736 | 420 |
| Demonstration PPO | 245,760 online steps, 3,720 complete evaluations | 396,233 | 168.760 | 1,100 |
| Critic ranking | 71 prefix attempts, 2,304 suffixes, zero updates | 1,514 + 47,290 | 35.901 | 760 |
| Total | One serial CPU worker, one attempt per job | **500,625 / 1,445,120** | **219.396** | **2,400 overall** |

PPO used 6,000 supervised Adam steps, 768,000 demonstration row draws, 9,600 native joint Adam updates and 2,457,600 native optimizer row uses. Diagnostics were scheduled at all five checkpoints. The archives retain all 30 native PPO model and optimizer snapshots. Per-cell training resets, evaluation steps, work and timing are in the native cell receipts. The R6 intervals include worker launch and shutdown and exclude queue wait and offline publication checks. Darwin process RSS at native receipt was 318,783,488 bytes for prefit, 455,409,664 for PPO and 413,777,920 for ranking (process lifetime high-water mark through that measurement). R6 serialized all three jobs. A read-only queue watcher briefly delayed dispatch and was ended before any R2 claim. [Combined debit](evidence/consumption.json)

| Job | R7 registration SHA-256 | Native execution receipt SHA-256 | Raw files |
|---|---|---|---|
| SAC prefit | `defd2c77d66a40b074fe28006bf0858ed7f38c6041227a1639790671e8142c1d` | `e04c7053f40768eed4da0e0669a5d0b308d5533694c1fb78e599bb5bb39f0c30` | [Raw ZIP](evidence/r2-prefit/raw.zip) · [Readback and archive hash](evidence/r2-prefit/readback.json) |
| PPO | `cc550b22f14e352d83b0394818544672974e1717067d233e03cba87e729a0bbc` | `30d83f37b87934bd688a5eaf042511760bae6835dbd74d59d0b2d2ea0deeb3b6` | [Raw ZIP](evidence/r2-ppo/raw.zip) · [Readback and archive hash](evidence/r2-ppo/readback.json) |
| SAC ranking | `e05d99aeb7edb31dd3cfbc5ba23879e0b9a05e478c307bda8418aab3c05847ae` | `2b074a7dcaa5ba8408a9120d158fd004479d02a80b8cfbf9e4f74ea6b68de47b` | [Raw ZIP](evidence/joint-ranking/raw.zip) · [Readback and archive hash](evidence/joint-ranking/readback.json) |

Each evidence directory contains the raw R6 grant, acquire, enter, release and independently verified events, R7 reservation, R6 independent QA receipt and native results. R5 received the shared prefix digest `7007d2bee9d23c3c7e9c06efceab2759657eb36da1f40a626fb49bc7e7787298` and debits any reconstruction and suffixes under its separate registration.

## Saved evidence and limits

The γ=.98/.99/.995/1 audit used the terminal reward at exponent T−1. At the two extremes, the frozen M3 IID SAC-over-PPO advantage was +0.183 and +0.384 realized reward. Revaluing saved paths leaves the trained policies fixed. R2a recorded 22,770 sampled occurrences of 715 interception terminal rows. Residence can be reconstructed for 34,043 preceding transitions, but actual precursor draws and complete replay/optimizer snapshots are missing. The original early-freeze screen remains negative at +4.33 pp interception, with +14.33 pp prevention. Signed repeat-epoch clipping remains unidentified. The E2 conditional Gaussian likelihood has a mathematical validation, while its native training integration remains untested. Close unchanged E1 and hold D2. [Saved audit and all six historical cells](SAVED.md) · [Remaining hypotheses](DISPOSITION.md)

Treat the fixed 0.10 auxiliary-imitation SAC design as the next **protected SAC retention test**. The frozen actors show a competent mean, and the earlier SAC training trajectories document loss after learning starts. Auxiliary imitation targets drift of that mean. The strong loss from stochastic deployment could persist even if imitation preserves it. Keep the registered stochastic deployment measurements separate from the optimization hypothesis. R2c retains its original crossed 2 × 2 seeds and 204,800/409,600 comparison across eight cells. Neither protected study has run. R2c controls can serve a future final benchmark only under a matched manifest. [Auxiliary runnable registration](auxiliary/HANDOFF.md) · [Long-budget runnable registration](long/HANDOFF.md) · [R7 auxiliary preparation](evidence/r2-sac-long.prepared.json) · [R7 R2c preparation](evidence/r2c.prepared.json)

The subsequent R3 benchmark proposal specifies 256 fresh IID and 256 held-out starts per version. R2c's registered endpoint panels contain 200 IID and 100 adaptive starts. A future benchmark could reuse compatible R2c native checkpoints if training contracts and pair assignments match, but it would still need an authorized assessment on the proposed populations. The demonstration-initialized candidates require their own matched training cells. [R3 benchmark proposal](https://github.com/assortedsphinx6/football-1v1-rl/blob/7927c6192d1ddb8b590e3dab32c30c59677e449c/results/r3_wave2/V2.md)

R5 subsequently reproduced all 64 shared states under its dependent reservation and charged 1,212 reconstruction steps, 512 restores and 9,799 suffix steps to R5. Those figures are separate from R2's 500,625 simulator transitions. The R2 readback command below was also run successfully on freshly extracted copies of all three published archives. [R5 dependent readback](https://github.com/assortedsphinx6/football-1v1-rl/blob/8067a9ba12ff698fb7ceda60d6a82df246195d8b/results/r5b/README.md)

## Independent readback

From this checkout, verify the evidence hashes, unpack each complete namespace into a fresh temporary directory and run the pinned Python scientific environment. The reader authenticates the native receipt and registration against the separate published pins, checks every raw file hash and recomputes the scientific results without simulator interaction. The original three official SAC endpoint files are needed for native model-loading parity tests, while the saved ranking readback uses the archived first-command Q values, outcomes and per-decision future log densities. The results report uncertainty across physical starts within this finite policy panel. Generalization across new fits, other continuation policies or different environments requires distinct evidence.

```sh
cd results/r2_wave2
shasum -a 256 -c evidence.sha256
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for job in r2-prefit r2-ppo joint-ranking; do
    folder=$(mktemp -d)
    unzip -q "evidence/$job/raw.zip" -d "$folder"
    ../../../football-1v1-rl/.venv/bin/python -IB authenticate.py "$folder" \
        "$(jq -r .receipt_sha256 "evidence/$job/readback.json")" \
        "$(jq -r .registration_sha256 "evidence/$job/readback.json")"
done
```
