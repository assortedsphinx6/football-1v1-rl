# Replay and trajectory evidence inventory

**Purpose:** list existing recorded trajectories that could show a goal, a save and a pre-shot interception, without new rollouts.

**What was done:** no simulator was run for this inventory, and no reserved (final_id or held_out) scenario was touched. Each row records whether an item is **recorded** (saved simulator output or a pinned deterministic fixture) or **illustrative** (drawn by hand from formulas).

## Recorded evidence already in the repository

| # | Asset | Path / commit | Bank · policy · scenario | Shows | Notes |
|---|---|---|---|---|---|
| R1 | Animated replay | `results/m1_ppo_replay.gif` (M1, integrated via PR #1, `3e30d26`) | Historical M1 evaluation · **M1 PPO smoke** (seed 17, 4,096 transitions) · first evaluation scenario, chosen before the run | Goal (conceded) | Historical pipeline demo; **not** an official learned policy. TODO keeps this honest selection |
| R2 | Terminal trajectory plot | `results/m1_ppo_encounter.png` (same) | Same encounter as R1 | Goal | Same caveats |
| R3 | Pinned greedy trajectories | `tests/test_m2.py::test_m1_golden_trajectory`; M1 pitch from `results/m1_smoke.json` | M1 development IDs **1000** (save, 34 steps), **1001** (interception, 46 steps), **1005** (goal, 28 steps) · greedy keeper · direct attacker | One of each outcome | Deterministic fixtures with SHA-256 of the quantized observation trace. Rendering them with `render.rgb_frame` would replay a fixed historical development scenario, not create new performance evidence. **Not rendered here** (no simulator run in this task) |
| R4 | Behavior traces | `results/m2_diagnostic_behavior.json` (`6dfec52`); trace IDs in `configs/m2_diagnostics.json` | Development bank (910000000–910000099) · stationary, greedy and M2 pilot/extended PPO and SAC · `trajectory_ids` | Per-frame keeper, attacker and ball positions with outcome | Development-only M2 policies, not M3 official checkpoints. Contents not inspected by me |
| R5 | Offline demonstration episodes | `results/m4_dataset/transitions.npz` + `episodes.json` (M4, frozen `m4-mixed-paired-v1`) | Train bank · greedy, rush, angle, random · 300 episodes. Train split has 122 saves, 32 interceptions, 86 goals | All three outcomes, with stored observations | Positions can be reconstructed **without simulation** as obs[0:2] × (25, 12) for the attacker, obs[4:6] for the keeper and obs[8:10] for the ball. Heuristic behavior, train bank, not a learned policy. Pick IDs from `episodes.json` by outcome |
| R6 | M3/M4 figures | `results/m3_official/learning_curves.pdf`, `endpoint_comparison.pdf`, `notebooks/review/README.md` gallery | Official evidence | Results, not replays | Coordinator 02 owns results slides |

## Illustrative assets in this package (not recorded)

| Asset | Content | Basis |
|---|---|---|
| `pitch.svg`, slide 2 | Schematic dribble and shot | `PROJECT_SCOPE.md` §4.1, `config.py` |
| `opponents.svg`, slide 4 | Direct, sinusoidal dribbling and adaptive aim selection, with stated parameter values | `opponents.py` formulas evaluated for attacker kinematics only (no keeper response, no environment step). The adaptive aim uses the five-aim clearance rule at an illustrative keeper position |
| `policy_interface.svg`, slide 3 | Observation → policy → actuator → environment loop | `env.py`, `evaluation.py` |

## Recommendation

For a goal / save / interception demo slide, use **R5**: plot three train-bank episodes, one per outcome and from the same behavior (for example greedy), from the committed NPZ with a short read-only script in ignored `artifacts/`. Then label them "recorded heuristic demonstrations, train bank".

The alternative is **R3**: render the three pinned greedy fixtures.

Do not present either as a learned policy. Any replay of an official M3/M4 checkpoint on a reserved scenario needs separate owner authorization.
