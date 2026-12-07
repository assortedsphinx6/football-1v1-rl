# Closure from saved first-wave evidence

Mohzak designed the five-arm feint and six goalkeeper comparators. The pilot used 200 starts in the replacement 1950100000 range. The original 940000000 pilot range remains quarantined because its prior consumption could not be authenticated. The fresh confirmation used 400 different starts in the 1980100000 range. Section 8 replicated the bait response. Its Rush A4 minus A2 scoring contrast was −1 percentage point [−3, +1], versus +3 [−1, +7] in Section 7. The stages remain separate. [Owner pilot](https://github.com/assortedsphinx6/football-1v1-rl/blob/eb14022/results/reactive_feint_v1/section_7_owner/README.md) · [Fresh confirmation](https://github.com/assortedsphinx6/football-1v1-rl/blob/84c8f5b/results/r4/section8/README.md)

## How different were cautious and Rush on the field?

Each comparison pairs the same physical start and attacker arm. Five arms contribute five dependent pairs per start. The cap counts below use all incoming cautious possession steps. Command and motion comparisons use the common prefix of live possession times. A terminal on either side ends that matched comparison. Post-step differences use the subset with a full 0.05 s on both sides. These are descriptive measurements on the recorded paths.

| Measurement | Section 7 | Section 8 |
|---|---:|---:|
| Start × arm pairs | 1,000 | 2,000 |
| Cautious possession commands | 32,688 | 65,279 |
| Radial cap active, steps / encounters | 800 / 334 | 1,759 / 735 |
| Lateral cap active, steps / encounters | 278 / 49 | 649 / 86 |
| Pairs with different submitted commands (>10⁻⁶ m/s) | 373 | 790 |
| Paired incoming possession frames | 32,681 | 65,257 |
| Mean paired requested-velocity difference | 0.01731 m/s | 0.02025 m/s |
| Matched full-step outgoing velocities | 32,322 | 64,459 |
| Mean paired outgoing-velocity difference | 0.00216 m/s | 0.00350 m/s |
| Mean incoming keeper-position difference | 0.00027 m | 0.00070 m |
| Mean Rush / cautious possession path length per encounter | 6.118 / 6.115 m | 6.096 / 6.093 m |
| Different terminal outcomes | 3 | 7 |

The radial cap limits the Rush request to √(2a max(distance − reach, 0)). The lateral component cap is √(2a·reach) = 3.347 m/s. In Section 8 the mean requested speed was 4.459 m/s for Rush and 4.438 for cautious. Mean outgoing speeds were 3.754 and 3.751 m/s. Mean absolute lateral velocities were 1.143 and 1.141 m/s. On full, interior steps, the common 8 m/s² acceleration ceiling bound on 24,231/64,459 Rush steps and 24,316/64,482 cautious steps. Section 7 shows the same pattern. Small average differences coexist with rare larger divergences. Section 8's maximum paired incoming keeper separation was 1.083 m. Two start–arm pairs also developed different attacker positions.

In the pilot, cautious converted two Rush interceptions and one Rush goal into saves. In confirmation, it converted three interceptions and four goals into saves. The other 997 and 1,993 terminal labels agreed. Six of the seven fresh discordances occurred under A1 and one under A2. A4 had none in either stage. Cautious altered some requests substantially, but usually for too few steps for the actuator to produce a large separation. These measurements do not establish a general scoring benefit or the effect of independently changing either cap. [Per-arm measurements and full terminal tables](motion.json)

## Which R1-B interception opportunities did SAC seed 1 miss?

| Attacker | Certified feasible / starts | Rush utilized | SAC seed 1 utilized | Matched discordance |
|---|---:|---:|---:|---|
| Direct | 11 / 32 | 10 / 11 | 10 / 11 | Same ten intercepted, same one missed |
| Dribbling | 9 / 32 | 9 / 9 | 5 / 9 | Four Rush-only interceptions |

The four Rush-only starts were 950042005, 950042009, 950042015 and 950042063. All 64 historical paths were complete. The remaining 44 starts were certified impossible before the incoming release. These fixed-panel differences motivate the direct/dribbling split in the new experiment. [Start-level accounting](motion.json) · [R1-B source and evidence](https://github.com/assortedsphinx6/football-1v1-rl/blob/08cc258/results/r4/r1b/README.md)

## Can a legal keeper rescue any of the eight open first-flight states?

Two conservative bounds exclude all eight. The narrowest margin is 0.00372 m beyond the 0.700 m reach, on PPO seed 1 at 950042037. The original 210 conceded shots now comprise **160 certified impossible and 50 previously witnessed feasible** from first observed flight. Each case is one policy encounter. This accounting neither requires another steering trial nor establishes what could have happened from reset. [Eight new certificates](eight.json) · [Original R4c witnesses and exclusions](https://github.com/assortedsphinx6/football-1v1-rl/blob/1c62b1d/results/r4/oracle/README.md)

| Physical ID | Policy | Radial lower bound (m) | Legal trajectory upper bound (m) |
|---:|---|---:|---:|
| 950042011 | PPO 1 | 0.89373 | 0.89378 |
| 950042017 | PPO 1 | 0.74355 | 0.74358 |
| 950042031 | SAC 0 | 0.82871 | 0.82875 |
| 950042031 | SAC 2 | 0.83733 | 0.83737 |
| 950042035 | SAC 2 | 0.77871 | 0.77877 |
| 950042037 | PPO 1 | 0.70372 | 0.70376 |
| 950042039 | SAC 2 | 0.77255 | 0.77259 |
| 950042044 | SAC 0 | 0.84174 | 0.84178 |

Let h = 0.05 s, A = 8 m/s², V = 4.5 m/s. At each tick the actual free velocity increment has norm at most Ah. In a signed coordinate, a wall can remove an adverse velocity component only at the wall opposite the desired direction. If that wall is farther away than Vnh for the remaining n ticks, keep the signed initial component in the projected velocity bound. Otherwise allow any adverse initial component to become zero immediately. At every later tick, add the absolute value of that coordinate's actual free increment. This bounds both the next outgoing component and the slope of the clipped segment. When clipping erases a favorable component it only reduces the projection. If an adverse component could be erased, the optimistic bound already started nonnegative. Induction therefore covers repeated wall contact and fractional motion through the last tick.

For a unit direction d, sum the coordinate bounds with weights |dᵢ|. Cauchy–Schwarz bounds the weighted absolute increments by Ah per tick. Write β for the resulting signed initial drift bound. The position support at t = jh + u, with j complete ticks and 0 ≤ u ≤ h, is at most

```text
d·k₀ + tβ + A[h² j(j+1)/2 + uh(j+1)].
```

The first certificate uses 720 directions, rectangle support and a separate Vt speed bound. It computes a safe lower separation over each of 256 subintervals per tick through the actual fractional crossing. It first bounds each affine keeper support by its larger endpoint, then takes the minimum of those upper bounds. This avoids assuming a capped envelope reaches its maximum at a subinterval endpoint.

For all eight states both coordinate checks show that every wall able to remove *adverse initial momentum* is unreachable before crossing. Thus β = d·v₀ in every direction. The reachable position is contained in a disc centered at k₀ + tv₀ with radius given by the acceleration term above. On each of 4,096 subintervals per tick, the second certificate computes the exact swept minimum distance of the ball from that moving center, minus the radius at the right endpoint. Both calculations cover the entire interval up to the goal plane, including interior contacts. The reported upper bounds come from actual bounded float32 requests propagated through the discrete actuator. The exclusions rely on the lower bounds, with a 10⁻⁷ m numerical margin.

## Reproduction

From the second-wave checkout, with Python on the pinned project environment and one numerical thread, run the commands below. Both only read historical data. The motion reader authenticates all six original files at each stage against the published Git receipts. The flight reader authenticates the saved landmarks and original classifications by SHA-256. R7's local consolidation receipt at 6809ee1 locates the retired directories.

```sh
python results/r4/wave2_saved/motion.py ..
PYTHONPATH=src python results/r4/wave2_saved/refine.py ../retired-checkouts/football-1v1-rl-r4-r1b/results/r4
```
