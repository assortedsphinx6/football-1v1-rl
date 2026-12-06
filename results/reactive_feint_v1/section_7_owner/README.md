# Reactive Feint v1 · Section 7 owner diagnostic

Against Rush, commitment-conditioned reversal (A4) scored on 41 of 200 starts (20.5%). Timed reversal (A2) scored on 35 (17.5%). The paired difference was **+3.0 percentage points**, with a 95% bootstrap interval of **−1.0 to +7.0 pp**. The point estimate falls below the registered 5 pp descriptive reference. The interval includes both zero and 5 pp. All registered activation checks passed. The results demonstrate that the rule activated and Rush responded to bait. They leave the size and direction of any scoring benefit uncertain.

Mohzak designed the experiment, implemented the five arms and cautious comparator, validated the mechanics, and sealed the collection, trace and analysis code. The owner took responsibility for the namespace amendment, single execution, readback and publication. [Mohzak’s reviewed implementation](https://github.com/assortedsphinx6/football-1v1-rl/commit/08e4280a5cf782e66bd45d0d0e6045d63b7922d4) · [Exact preregistered amendment](https://github.com/assortedsphinx6/football-1v1-rl/commit/61ed113738514ef9522505fe37349a087623fdb0)

## Outcomes on all assigned starts

Each cell contains 200 encounters. Entries give attacker goals. A0 went straight, A1 continued through the bait, A2 reversed on a timer, A3 cut reactively without bait, and A4 reversed only after its commitment criterion was met.

| Goalkeeper | A0 | A1 | A2 | A3 | A4 |
|---|---:|---:|---:|---:|---:|
| Stationary | 144 | 145 | 145 | 144 | 145 |
| Random | 151 | 153 | 152 | 151 | 153 |
| Greedy | 47 | 63 | 52 | 34 | 62 |
| Rush | 36 | 46 | 35 | 33 | 41 |
| Angle-aware | 103 | 100 | 104 | 105 | 100 |
| Cautious pursuit | 36 | 45 | 35 | 33 | 41 |

Across the matrix there were 2,634 goals, 2,617 saves, 749 interceptions, zero misses and zero truncations. For the primary comparison, both arms scored on 30 starts, A4 alone scored on 11, A2 alone scored on five, and neither scored on 154. The truncation bounds coincide at +3.0 pp. Each interval resamples whole physical IDs in ascending order using 10,000 common PCG64 draws with seed 1380336211. The comparisons condition on these fixed keeper policies. Intervals are unadjusted for multiplicity. The machine-readable files give outcome counts, steps, prevention, conditional shot saves, release geometry, discordances, activation and all 24 contrasts. [Cell table](cells.csv) · [Complete registered summary](summary.json)

![Goal incidence contrasts with paired 95% bootstrap intervals](paired_contrasts.png)

The Rush A4−A1 contrast was −2.5 pp (−6.5 to +1.5), and A4−A3 was +4.0 pp (0.0 to +8.0). Cautious pursuit also gave +3.0 pp for A4−A2. The Rush-minus-cautious interaction was 0.0 pp on every paired start, yielding a degenerate [0.0, 0.0] interval. The cautious caps did activate. In A4 they limited 151 radial requests and 19 lateral requests across 6,541 pre-shot actions. The lateral test follows the radial cap. The identical scoring contrast applies to this allocation.

## Bait response, realized reversals and release

| A4 measure | Greedy | Rush | Cautious |
|---|---:|---:|---:|
| Baited / 200 | 143 | 143 | 143 |
| Switched | 8 | 63 | 63 |
| Realized opposite motion | 8 | 63 | 63 |

All 134 switches across the three pursuit keepers produced opposite motion. Switches occurred at bait ages 5, 6, 7, 8, 9 and 11. Rush A1 had 91 legal releases following bait. Against Rush, 57 of the 63 A4 switches reached the full opposite heading. Mandatory release interrupted the other six. Over those 63 switches, mean opposite-motion time was 0.523 s, mean opposite displacement was 0.569 m, and mean net displacement toward the opposite side from the switch was 0.427 m. The latter includes motion toward the bait while the attacker was turning.

The pre-bait A0 and A1 state and keeper-action prefixes matched through the onset decision. At the registered six-step landmark, all 143 baited Rush pairs were still in possession in both arms. The other 57 assigned pairs had no bait onset. Mean signed keeper velocity changed by −0.020 m/s in A0 and +1.168 m/s in A1. The paired difference in change was **+1.188 m/s toward the bait** (95% interval +1.125 to +1.249). This supports a short-term keeper response among the eligible pairs. Coverage was only 3/200 for stationary and 13/200 for random. In the stationary comparison, 9,500 of 10,000 draws included an available pair.

The goal contrast compares the complete A4 and A2 rules. Against Rush, A4 was intercepted before release 55 times and A2 was intercepted 47 times. Both released on 145 starts, and only A2 released on eight. Among common releases the median time difference was zero and the 10th–90th percentile range of the signed lateral release-position difference was −0.661 to +0.581 m. Differences in shot geometry and in which starts reached release remain possible explanations for the scoring difference.

The figure uses the predeclared lowest ID, 1950100000. Against Rush, A1 and A4 both baited and were intercepted. Against cautious pursuit, the timed reversal released and was saved, while A4 never switched and was intercepted. In the velocity panels the dotted line marks the six-step landmark. Negative velocity means movement away from the bait side.

![First assigned Rush and cautious trajectories with matched keeper velocity](first_start.png)

## Namespace and provenance

The original interval [940000000, 940000200) remains quarantined. A separate private Feint completion was previously reported, and its physical-start ledger could not be authenticated. The owner run used zero IDs from that interval. Private unreported allocations remain outside the audit’s coverage.

Before collection, the owner checked 34 named historical/prospective intervals from the learned-accuracy inventory and the reactive-release configuration. The search covered fetched branch and pull-request refs, local history and reflogs, local worktrees including ignored experiment outputs, and project archives. The content scan inspected 720 Git text blobs, 4,517 local text files and 593 archive members for candidate IDs and overlapping interval literals. The only match was the owner tracker proposing this same replacement. The local process check found no competing collector. [Owner tracker at audit](https://github.com/assortedsphinx6/football-1v1-rl/blob/ab042ced4b9d3a5df2e8eb99d02ae5db7817d29f/TODO.md#L153) · [Prior interval inventory](https://github.com/assortedsphinx6/football-1v1-rl/blob/fa18e7ff2fe824aafb62e490f6ce61a20930882e/results/learned_shot_accuracy/allocations.json)

The amendment changed four files. The only production-runner edits were the ID bounds and exclusive output path. Six offline diagnostic tests passed, including forbidden-range and boundary checks. All 17 source hashes, the ordered schedule and the seal were independently reproduced. Mohzak’s Section 6 receipt and its 15 previously passing cases were preserved. The owner verified the published amendment head before collection.

| Binding | Value |
|---|---|
| Owner allocation | [1950100000, 1950100200) |
| Published registration commit | `61ed113738514ef9522505fe37349a087623fdb0` |
| Original seal | `0e081a7e869769e1b5f29eca503efc3e46c9e932a9652875ae8f008311c0ea6c` |
| Amended seal | `bfdaf7c2f730596bc957899b3dd133299c163571bac4bb9911cc85e5f42c5944` |
| Ordered assignments SHA-256 | `c9e989b3094591d9ab2d90e76a61e986108df48706c944944b7e1e6fd269a985` |

## Execution and authentication

The owner ran one serial collection and one sealed offline verification on December 6, 2026, using Python 3.11.4, NumPy 2.2.6 and Gymnasium 1.2.2. The external watchdog set the numerical thread limits to one and enforced one shared 1,800-second deadline. Collection including startup took 72.61 s. Readback took 48.85 s. Total elapsed time was **121.46 s**. Both processes exited successfully. There were zero retries and zero learning updates. [Exact watchdog](execution_watchdog.py) · [Commands, runtime and verification receipt](verification.json)

All 6,000 attempted resets completed. The 12,000 journal records reconcile to **237,314 attempted and verified transitions** out of 960,000 allowed. The longest encounter used 78 of 160 allowed transitions. At 240 bytes per transition, the binary trace occupies exactly 56,955,360 bytes. Readback checked assignment order, offsets, paired physical states, physical transition and outcome witnesses, induction and the full registered summary. A separate calculation reconstructed all 30 outcome cells and reproduced the 24 goal contrasts, interaction and bootstrap intervals directly from the episode ledger.

The lossless archive contains all six original files, including the packed trace, complete episode and attempt journals, runtime manifest, original summary and completion receipt. Each decompressed member was compared byte-for-byte by SHA-256 with its original. Archive SHA-256 is `0458dbab7b3d8f9f292dfd5b8456f3ba42372dda7efc6b51337dfc3712860d7e`. A reviewer can repeat offline readback from a checkout containing the amended seal using the pinned environment and these commands. [Complete evidence archive](section-7-evidence.tar.xz)

```sh
mkdir -p artifacts/reactive-feint-v1
tar -xkJf results/reactive_feint_v1/section_7_owner/section-7-evidence.tar.xz -C artifacts/reactive-feint-v1
PYTHONPATH=src VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B -m football_rl.reactive_feint_diagnostic verify --stage section-7 \
  --output artifacts/reactive-feint-v1/section-7-diagnostic-1950100000
```

**Proposed owner checklist update.** Mark the amended 200-start allocation consumed and Section 7 complete with authenticated outcomes and passing activation. Keep the original interval quarantined and Section 8 unexecuted.
