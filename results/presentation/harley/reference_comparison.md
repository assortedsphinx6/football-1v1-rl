# Reference vs. enhanced environment

**Sources:**
- Reference: [IIT Kanpur CS698R Penalty Shot Keeper @ c70199b](https://github.com/Exploration-Lab/CS698R-Project-Penalty-Shot-Keeper-6/tree/c70199b72f7ac15f4c0ec2b45b736d41036eb08e). Rules are as audited in `docs/REPLICATION_AUDIT.md` (Nov 30, 2026) and reproduced in `src/football_rl/reference.py` / `tests/test_reference.py`.
- Our environment: `PROJECT_SCOPE.md` v3.1 §4, `src/football_rl/config.py`, `env.py` and `opponents.py`.

Rows marked **[authors]** restate the reference authors' report or source. Rows marked **[reproduced]** are behaviors our independent implementation reproduces in tests. Everything in the middle column describes the pinned source, not a realistic penalty model.

| Aspect | Reference (IIT Kanpur) | Our enhanced environment | Why it matters |
|---|---|---|---|
| Coordinates and time | Normalized; attacker forward step v = (0.77 + 0.75)/90 = 1.52/90 per step; no physical units | Metres and seconds; pitch segment [0, 25] × [−12, 12]; dt = 0.05 s | Physical units let us state speeds, reach and timing assumptions explicitly and check them against data |
| Start | Attacker (−0.75, 0), keeper (0.75, 0) **[reproduced]** | Attacker x = 25 − U(14, 20), y ∈ [−5, 5]; keeper (23.5, 0) at rest | Randomized seeded starts give independent train / development / final / held-out scenario banks |
| Keeper action | One scalar in [−1, 1]; **x fixed**; lateral step (2v/3)(1 + 0.85θ)·a, where θ counts saturated streaks of \|a\| ≥ 0.8 (acceleration/streak mechanic) **[reproduced]** | Box action a ∈ [−1, 1]²; target velocity 4.5·a / max(1, ‖a‖₂) m/s; ‖Δv‖ ≤ 8·dt = 0.4 m/s; movement bounds x ∈ [13, 24.5], \|y\| ≤ 12 | Coming off the line and narrowing the angle become possible. These are the strategies the project asks whether RL discovers |
| Attacker | Controls its lateral trajectory every step until the end; sine and Smurve attackers **[authors]** | Scripted: dribble (direct or sinusoidal heading), then **one** shot; attacker stops after release. Held-out adaptive attacker picks shot placement at release | A real finishing decision (when and where to shoot) separates the dribble phase from the shot phase |
| Ball | No separate ball; the attacker itself must reach the line | Ball attached while dribbling, then independent straight ground flight at 15–25 m/s toward an aim within ±3.4 m | The keeper must react to a fast, independently moving ball, not only to the attacker |
| Goal | Goal if the leading edge reaches the line, **anywhere across y** (0.77 − (x + 1/64) < 0.001) **[reproduced]** | Finite goal y ∈ (−3.66, 3.66) (7.32 m, strict); post equality or wide = miss; sideline exit = miss | Positioning relative to the posts matters; the attacker can miss |
| Contact and ordering | Strict axis-aligned overlap at step endpoints (\|Δx\| < 3/128, \|Δy\| < 35/192); **goal tested first** **[reproduced]** | Swept test along straight-line motion within a step (combined reach 0.7 m); earliest of contact, goal-plane or field crossing wins; exact goal/contact tie counted as goal | Fast shots cannot tunnel between frames; the event order is physical, not a fixed priority |
| Termination | Save or goal; no separate timeout in the class | Goal / save / interception / miss; 8 s (160-step) technical truncation with reward 0, reported separately | Truncation is distinguishable from success; offline bootstrapping uses the true terminal mask |
| Learner input | Native tuple flattened to **47** inputs (four coordinates and two one-hot counters) **[authors]**; our reference module keeps the same information in **six scalars** [x, y, keeper x, keeper y, θ, i + 3] **[reproduced]** | **14** normalized float32 fields: attacker, keeper and ball (x, y, vx, vy), phase, elapsed time; shot parameters hidden | Partial observability is explicit in both; neither is a fully observed MDP |
| Reward | Base ±1 terminal; training wrapper can replace the terminal reward with 2·exp(−k d²) − 1 **[authors]** | Sparse ±1 terminal (+1 save, interception or miss); γ = 0.99. An adapted distance reward was tested in development and **rejected** (it rewarded close concessions) | Shaping choices change what is learned; official runs used the sparse reward |
| Reported learning results | PPO best test mean 0.96 ± 0.28 (sine) and 1.0 (Smurve); DDPG/TD3 1.0 **[authors]**. **No verified SAC score**; logs empty | Our own M3/M4 results; see README | **Not comparable.** Different tasks, opponents and evaluation protocols. We reproduce the reference dynamics and fixtures, not its learning results |

**Reproduced fixtures** (`tests/test_reference.py`; audit table):

| Actions from the default reset | Outcome |
|---|---|
| Both play 0 throughout | save on step 88, reward +1 |
| Attacker plays +1 throughout, keeper 0 | goal on step 90, reward −1 (lateral wall reached) |
| Keeper 0; attacker +1 on steps 1–12, 0 on 13–88, −1 on 89–90 | goal on step 90: the first overlap coincides with the goal test, which wins |
