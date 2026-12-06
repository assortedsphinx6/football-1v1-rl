# Section 8 · Fresh reactive-feint confirmation

Against Rush, the commitment-conditioned reversal (A4) scored on **68/400** starts (17.0%) and timed reversal (A2) on **72/400** (18.0%). The primary paired difference was **−1.0 percentage point**, with a 95% whole-start bootstrap interval of **−3.0 to +1.0 pp**. The interval includes zero and lies below the registered +5 pp descriptive reference. The fresh confirmation provides no evidence of an improved scoring rate from substituting A4 for A2 against this fixed Rush keeper.

The accepted 200-start Section 7 pilot separately gave +3.0 pp [−1.0, +7.0]. Both stages retained every assigned start. The primary estimates are reported separately. Mohzak authored the design, mechanics, paired analysis and trace verifier. The owner conducted the pilot and this prospective confirmation. [Accepted pilot](../../reactive_feint_v1/section_7_owner/README.md) · [Published fresh registration and source](https://github.com/assortedsphinx6/football-1v1-rl/commit/49081778b553adb786d5af5bf709ccc4f770d46e)

## Outcomes

Each entry is the number of goals among 400 encounters. A0 went straight, A1 continued on the bait heading, A2 reversed on a timer, A3 made an unbaited reactive cut and A4 reversed conditionally.

| Keeper | A0 | A1 | A2 | A3 | A4 |
|---|---:|---:|---:|---:|---:|
| Stationary | 299 | 300 | 299 | 299 | 300 |
| Random | 292 | 292 | 290 | 292 | 292 |
| Greedy | 95 | 150 | 101 | 78 | 145 |
| Rush | 72 | 79 | 72 | 61 | 68 |
| Angle-aware | 178 | 180 | 181 | 189 | 179 |
| Cautious | 72 | 75 | 72 | 61 | 68 |

Rush conceded to A4 alone on seven starts, A2 alone on eleven, both on 61 and neither on 321. With zero truncations the primary truncation bounds coincide at −1.0 pp. Rush A4−A1 was −2.75 pp [−5.0, −0.5], A4−A3 was +1.75 pp [−0.75, +4.25], and A1−A0 was +1.75 pp [−1.0, +4.5]. These secondary intervals are unadjusted. All 24 paired comparisons used the same 10,000 bootstrap draws over the 400 physical starts and condition on the fixed keeper policies. Cautious gave the same A4−A2 goal difference as Rush on every ID. Its degenerate interaction interval [0, 0] describes the observed pairs. In A4, the cautious radial cap applied to 334 and lateral cap to 55 of 13,062 pre-shot requests. [30-cell outcomes and rates](cells.csv) · [Full analysis with discordances, geometry, censoring and bounds](summary.json)

![Paired goal differences and bootstrap intervals](paired_contrasts.png)

## Bait response and movement

A4 baited on 266/400 starts against each pursuit keeper. Greedy switched on 10, Rush on 129 and cautious on 127. All 266 switches realized opposite motion. Switch ages spanned steps 5–11. There were 155 legal A1 releases after bait against Rush. The original absolute activation checks and the descriptive rate-equivalent checks (80 baits per pursuit keeper, 40 switches for at least one, ≥half realizing opposite motion) all passed. No threshold was fitted to either stage.

Against Rush, all 266 baited A0/A1 pairs remained available at the six-step landmark. The other 134 starts had no bait onset. State and action prefixes matched at onset. Mean signed keeper velocity change was +0.022 m/s in A0 and +1.176 m/s in A1. The paired difference was **+1.154 m/s toward the bait** [1.108, 1.201]. The conditional response reproduced the pilot’s +1.188 m/s [1.125, 1.249]. It establishes a lateral response to the bait among eligible starts. Its contribution to scoring remains unresolved.

Of 129 Rush A4 switches, 127 reached the full opposite heading and two were interrupted by mandatory release. Mean opposite motion lasted 0.590 s and covered 0.669 m. Mean net opposite displacement from the switch was 0.530 m after counting continued motion toward the bait during the turn. Rush intercepted A4 before release on 125 starts and A2 on 114. Both arms released on 275 starts, and only A2 released on eleven. Among common releases the median time difference was zero. The 10th–90th percentile range for signed lateral release-position differences was −0.597 to +0.567 m. The primary contrast includes release selection, timing and geometry.

The prespecified first ID was 1980100000. Rush saved A1 after release and intercepted A4 before release. Cautious intercepted both A2 and A4. In the right panels, the dotted line marks the six-step matched landmark.

![Recorded trajectories and matched keeper velocities on the first assigned ID](first_start.png)

## Evidence and review

The prospective interval [1980100000,1980100400) is consumed. The original 940000-series pilot and 940001-series assessment allocations remain quarantined because earlier private use could not be authenticated. The accepted Section 7 branch and result bytes were preserved. The scientific population used only its 400 prospective IDs. One serial collection produced 5,131 goals, 5,218 saves, 1,651 interceptions, zero misses and zero truncations across 12,000 encounters. No training, retries or discarded assignments. [Prospective protocol](PROTOCOL.md) · [Source seal and assignment hash](seal.json)

Collection including startup took 261.40 s and sealed readback took 155.37 s, for a shared external elapsed time of 416.77 s under the 1,800 s ceiling. All 473,388 transitions and all 12,000 assignments verified. A second ledger calculation reproduced every cell and all paired goal intervals.

The archive contains the original complete manifest, packed transitions, episode ledger, attempt journal, original summary and completion receipt. At 240 bytes per transition the full trace accounts for 113,613,120 bytes. The longest encounter used 82 of the 160 allowed transitions. Readback checks states, actuator and outcome witnesses, matched starts and induction, offsets and recomputed summaries. The receipt includes external timing, independent ledger and paired-bootstrap reconciliation, archive hash and per-file hashes. [Complete lossless archive](section-8-evidence.tar.xz) · [Verification receipt](verification.json)

For offline review in a fresh checkout of this result, extract the archive into artifacts/reactive-feint-v1 and run the verify command with the pinned Python environment.

```sh
mkdir -p artifacts/reactive-feint-v1
tar -xkJf results/r4/section8/section-8-evidence.tar.xz -C artifacts/reactive-feint-v1
PYTHONPATH=src VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B -m football_rl.reactive_feint_section8 verify --stage section-8 \
  --output artifacts/reactive-feint-v1/section-8-fresh-1980100000
```
