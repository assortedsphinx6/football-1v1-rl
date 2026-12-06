# R4c · Which conceded shots could still have been saved?

At the first observed flight state of the 210 R1-B goals, the mathematical follow-up certifies **152 impossible saves**, constructs **50 feasible saves**, and leaves **8 unresolved**. The registered R1-B method gave 137, 34 and 39, respectively. Of those 39 open cases, directional bounds excluded 15 and legal command paths resolved 16. This is an offline refinement on the same recorded states, with zero additional simulator resets or policy evaluations. The unit here is a policy encounter. Several keepers faced the same physical start. [Registered comparison](../r1b/README.md) · [All 210 certificates](flight_certificates.json) · [Calculation](flight.py)

| Endpoint conceding the goal | Impossible | Feasible | Unresolved |
|---|---:|---:|---:|
| Rush | 10 | 0 | 0 |
| PPO 0 | 24 | 9 | 0 |
| PPO 1 | 26 | 10 | 3 |
| PPO 2 | 26 | 12 | 0 |
| SAC 0 | 23 | 8 | 2 |
| SAC 1 | 13 | 3 | 0 |
| SAC 2 | 30 | 8 | 3 |

Rush's ten conceded goals were beyond rescue from the first observed flight state. Its positioning before that state could have changed the set of shots faced. A feasible alternative uses the recorded physical state and an oracle choice of command. This does not establish that a learned observation-only policy could identify that choice.

## From reset to the release decision

Let the decision interval be h = 0.05 s, maximum speed V = 4.5 m/s, acceleration A = 8 m/s² and reach R = 0.7 m. The keeper updates velocity before advancing position. Starting at rest, its maximum travel by n complete steps and a fraction f of the next step is

```text
D(n,f) = h Σ[j=1..n] min(jAh,V) + fh min((n+1)Ah,V).
```

The triangle inequality bounds each free speed by the previous speed plus Ah. Speed saturation, clipping to the rectangle and removal of outward velocity can only reduce the travelled length. Straight acceleration from rest attains the bound in a wall-free direction. At a full tick a straight displacement to any legal endpoint within this radius is attainable. Scale every directed speed in the maximizing sequence by the same factor and command that next velocity. This respects both actuator limits, reaches the chosen endpoint, and stays in the convex rectangle. For example the wall-free travel budget at one second is 3.345 m.

For each observed possession node, project the ball onto the legal rectangle and move toward that point by at most the travel budget. Its separation is a constructive upper bound on minimum separation. Across each of 16 subintervals per tick, subtract the *end-time* travel budget from the minimum distance of the swept ball to the reset point. Take the larger of that value and the distance between the ball bounding box and keeper rectangle. The smallest such lower bound over the horizon applies to every admissible control. An upper bound strictly inside R witnesses feasible contact. A lower bound above R rules it out. Equality within the registered numerical tolerance stays open unless a recorded legal interception supplies a witness. The possession horizon ends at incoming release. All 64 R1-B starts had complete exogenous paths, producing 20 feasible and 44 impossible opportunities. A frozen trajectory ceases to represent the counterfactual if the attacker chooses its next heading in response to the alternative keeper.

## Momentum, walls and the flight envelope

With no wall and constant requested velocity w, the free update advances toward w by at most Ah in Euclidean norm. After j ticks its velocity is v₀ + min(1, jAh/‖w−v₀‖)(w−v₀), with v₀=w as the constant case. Starting with projected velocity s>0 along a chosen axis, maximum braking yields a minimum continuing displacement through the last strictly positive tick of h Σ max(s−jAh,0) before reversal. For s=1.5 m/s this sum is 0.105 m. A zero desired velocity reaches rest on tick four. This is the discrete, unobstructed calculation. A wall can absorb outward momentum sooner. Following the simulator, a wall clips the planned endpoint, removes the outward velocity component at a full-step boundary, and retains the projected segment slope in the snapshot of an interior terminal contact.

For a unit direction d, free acceleration increases d·v by at most Ah each tick. In a coordinate, hitting the lower wall can increase that projection only when the direction component is positive. Hitting the upper wall can increase it only when that component is negative. The same sign test covers clipping the displacement toward the wall. If every wall capable of an increase lies farther than Vnh from the initial coordinate over the entire n-tick horizon, those events cannot occur. The projected speed in step j is then at most min(V, d·v₀ + jAh). In all other directions use V. Integrating these bounds supplies an upper support value for keeper position, further bounded by the rectangle's support. On a subinterval the integrated bound is linear before applying the rectangle cap. The capped linear function is monotone on that subinterval, so its maximum occurs at an endpoint.

For every thirty-second of a tick, take the smaller projected ball endpoint minus the larger keeper support endpoint. Maximize over 32 directions to lower-bound Euclidean separation, then minimize over the subintervals through the fractional goal crossing. Combine with the original R1-A lower bound by taking their maximum. This relaxes the controller and respects wall reactions. Its failure to exclude contact gives no positive feasibility result.

## Constructive controls and time to contact

For inner witnesses, propagate 65 fixed normalized requests through the registered projected actuator: zero, plus half and full norm in 32 directions. The command uses the action precision accepted by the simulator. Update velocity and clip each endpoint afresh, including every wall reaction. Ball and keeper positions are affine on a tick. If r is their initial difference and z their relative full-step displacement, the minimizing fraction is clip(−r·z/‖z‖², 0, 1), with fraction zero for a stationary difference. Restrict this calculation to the permitted fraction of the final tick. The first entry solves ‖r+qz‖²=R². R4c requires a strictly interior separation and a first contact before the legal goal by the numerical margin. A legal goal wins an exact tie. The recorded witness time is the earliest certified entry found among these commands. It is an upper bound on optimal time to contact.

Three initially unresolved cases illustrate the distinction.

| Recorded first-flight state | Outcome of refinement |
|---|---|
| SAC 0, ID 950042009 | The normalized constant request (−0.1950903, +0.9807853) enters reach at 0.427890 s, before the 0.464564 s crossing. Its witness segment reaches 0.689894 m. |
| SAC 2, ID 950042004 | Every admissible control stays at least 0.764728 m away throughout the 0.420170 s horizon. |
| PPO 1, ID 950042011 | The minimum separation lies between 0.661767 and 0.894611 m. The bounds straddle 0.7 m. |

A separate earliest-event check propagated every feasible witness as a normalized float32 command from its recorded state. All 50 reached a legal save before the plane. [Witness readback](check_witnesses.py)

Three analytical regression tests passed for an incoming shot, an unreachable shot and reflection with a possible wall reaction. The initial reflection test exposed a floating-point cardinal direction with a spurious signed component. Representing the four axes exactly corrected the asymmetric wall test. The aggregate refined labels were identical before and after that correction. [Analytical tests](test_flight.py)

## Policy comparison and scope

Section 8 supplies the independent matched hold, cautious and Rush comparison. On 400 straight A0 starts, stationary hold prevented 101 goals (25.25%), while Rush and cautious each prevented 328 (82.0%). Against A4 they prevented 100 (25.0%), 332 (83.0%) and 332 (83.0%), respectively. Rush and cautious had identical A4 terminal labels on every ID. Their A1 terminal labels differed on six IDs. [Section 8 population and traces](https://github.com/assortedsphinx6/football-1v1-rl/blob/84c8f5b08bfc99b9e96968917ba9ba8c83c54434/results/r4/section8/README.md) A4 steering depends on keeper motion, so policy changes can change the attack as well as the defender. These realized comparisons and the R1-B exogenous path certificates answer different questions.

Adaptive release timing has separate matched evidence. At 4° engineered noise, 74 fixed-timing Rush interceptions disappeared under reactive timing, while Angle never triggered an early release. The earlier 256-start study found a +19.92 pp timing-by-noise interaction on the Rush-minus-Angle prevention gap. It supplies no joint feint effect. The existing 2,600-encounter calibration sensitivity panel also constrains physical interpretation: for reach 0.5/0.7/0.9 m, Rush prevention on its 100-start development panel was 69/75/85%. All certificates above use the frozen 0.7 m model. [Reactive timing handoff](https://github.com/assortedsphinx6/football-1v1-rl/blob/a877c359da0172abb26932c198aa13f28b290ef4/results/reactive_release_v1/empirical/HANDOFF.md) · [Calibration sensitivity panel](../../../results/m2_data_calibration.json)

The matched table retains the discordances for hold, cautious and Rush on every arm. [All 15 matched contrasts](matched_keepers.csv)

R4 coordinated with R3 and R7 for any future combined study. R7 owns synthetic parity and hook-order tests, including initial overlap, release on incoming state, steering only during retained possession, and shot noise sampled only for release. A disabled hook must preserve the single-factor traces, and steering must not see the current keeper action. R3 owns prospective combined registration after parity acceptance and separate owner release. R4 executed only its two registered experiments. The attainable local possession and flight optima use different starting states and cannot be added into a globally optimal policy.
