# Phase A1 | Reference implementation audit

**November 30, 2026 · For group review.** The IIT Kanpur source is sufficient to specify the joint dynamics and reproduce terminal examples. Its published comparison covers PPO, DDPG and TD3. SAC has source and a checkpoint, but no verified score. E1 can replicate the PPO task and compare SAC under matched conditions. E2 can extend the published evaluation with a frozen, cross-opponent comparison.

**Historical record (December 3 clarification):** This audit predates the approved enhanced v3 direction. Its proposed E1/E2, stack and next steps describe the November 30 reference-only plan, not current instructions. The original reference evidence is preserved unchanged below. Follow [PROJECT_SCOPE.md](../PROJECT_SCOPE.md) and [TODO.md](../TODO.md) for the current enhanced environment, approved diagnostics and status. Full historical PPO learning replication remains optional; no verified historical SAC score.

## Evidence and repository state

Our checkout began clean on `main` at `e223553b61aec05ed1e3979ee202efe73789c903`, matching local `origin/main`. The only tracked files were README.md, AGENTS.md, PROJECT_SCOPE.md and .gitignore. This audit is on `phase-a1-reference-audit`. The governing specification is [historical scope v2](https://github.com/assortedsphinx6/football-1v1-rl/blob/e223553b61aec05ed1e3979ee202efe73789c903/PROJECT_SCOPE.md).

The reference is Akshat Sharma, Devanshu Singla, Naman Gupta and Sarthak Rout’s IIT Kanpur project, supervised by Prof. Ashutosh Modi. Public HEAD and the external sparse checkout both gave `c70199b72f7ac15f4c0ec2b45b736d41036eb08e` (November 29, 2021). We inspected the source and Git tree, the locally supplied nine-page report and 25-slide deck, and relevant private course materials. The reference tree contains no explicit license file. Independent implementation with attribution is the proposed reuse boundary. [Pinned reference tree][ref] · [Report][report] · [Presentation][slides]

## One encounter in the reference

| Component | Behavior in the pinned source |
|---|---|
| Reset and action | Attacker starts at `(−0.75, 0)`, keeper at `(0.75, 0)`. Joint action is a dictionary with one float32 Box of shape `(1,)` per player (`puck`, `bar`). Both inputs are clipped to [−1, 1]. |
| Attacker | Let `v = (0.77 + 0.75)/90`. Each step adds `v` to x and `v × attacker_action` to y. Clip y to [−1, 1]. There is no separate shot. |
| Keeper | x is fixed. Using the **previous** counter `θ`, add `(2v/3)(1 + 0.85θ) × keeper_action` to y and clip it to [−1, 1]. Then update the signed streak `i`. At either wall, or for an action strictly between −0.8 and +0.8, clear it. Otherwise count toward +3 or −3, saturating there. A reversal from a nonzero opposite streak consumes one step clearing it to zero. Set `θ ← θ + 1` if the new streak has magnitude 3, else set `θ ← 0`. The fourth consecutive maximal action first moves at increased speed. A reversal still moves at the old speed on that step. |
| Observation | Native tuple is `((xA,yA),(xG,yG),θ,i+3)`, starting with `(θ,i+3)=(0,3)`. The two position Boxes have bounds [−1,1]. The two discrete fields have 36 and 7 categories at the default horizon. Training uses Gym flattening, giving **47 inputs** (four coordinates and two one-hot vectors). The six scalar fields in scope §9.3 would change the learner’s representation. |
| Termination | After both moves, first award a goal if `0.77 − (xA + 1/64) < 0.001`, anywhere across y. Otherwise award a save if **both** `abs(xA−xG) < 3/128` and `abs(yA−yG) < 35/192`. These strict axis-aligned overlap tests use the internally doubled diameter, keeper width and keeper length (1/32, 1/64, 1/3). Equality alone gives no save. Checks use the step endpoints. The parameter named `max_episodes` sets speed. There is no separate timeout in the class or its registration. |
| Reward | The environment returns a single keeper reward of 0 during play, +1 for a save or −1 for a goal. The two-agent policy wrapper negates the reward for the attacker’s batch. The training wrapper can **replace the terminal reward** with `2 exp(−k d²) − 1`, where `d = abs(xA−xG) + abs(yA−yG)` after the move. Intermediate rewards stay zero. Config selects `exp` (k=3) for training and base reward for test. `puck_exp` uses k=25 before the attacker sign flip. A close miss can yield positive shaped keeper reward. |

The report’s multiplier starts at 1 and increases by 0.85. The code stores an integer counter starting at zero and constructs that multiplier at movement time. Slide 3’s initial indicator is signed zero. The emitted indicator is shifted by three. The report describes paired rewards, additional linear/rational shaping experiments, and a negative value of k for attacker training. The checkout returns a scalar and implements only the two decaying exponentials and base mode. Scope’s “crossing” means the **leading edge with tolerance**, rather than a center crossing. [Dynamics][env] · [Training wrapper][wrapper] · [Reward config][envconfig] · [Report §§3–5][report]

**Observed fixtures.** We ran the unedited reference class headlessly, supplying Gymnasium for its legacy Gym import in a disposable Python process. Only the base class and spaces were exercised. The old trainer, renderer and checkpoints were not run.

| Actions from the default reset | Observed outcome |
|---|---|
| Both play 0 throughout | First save on step **88**, keeper reward +1. |
| Attacker plays +1 throughout, keeper 0 | Attacker reaches the lateral wall. Goal on step **90**, reward −1. |
| Keeper 0. Attacker plays +1 on steps 1–12, 0 on 13–88, −1 on 89–90 | Lateral gap 0.185778 on step 89, 0.168889 on step 90. First overlap coincides with the goal test. **Goal**, reward −1. |
| Keeper plays +0.8 three times, then −0.8 four times | Emitted indicators `4,5,6,3,2,1,0` and counters `0,0,1,0,0,0,1`. |

<details>
<summary>Repeat the three terminal probes from the external checkout</summary>

```sh
git rev-parse HEAD
python3 -B - <<'PY'
import runpy
import sys
import gymnasium

sys.modules["gym"] = gymnasium
env = runpy.run_path("gym-env/gym_env/envs/penalty_shot.py")["PSE"]()
for actions in ([0] * 90, [1] * 90, [1] * 12 + [0] * 76 + [-1] * 2):
    env.reset()
    for action in actions:
        _, reward, done, info = env.step({"puck": float(action), "bar": 0.0})
        if done:
            print(info["steps"], reward)
            break
PY
```

On this machine `python3` in the probe was Anaconda 3.13.5. Source inventory used `git ls-tree -r HEAD saved_policies saved_renders`. Hardware checks used `sysctl -n machdep.cpu.brand_string hw.physicalcpu hw.logicalcpu hw.memsize`, `sw_vers`, `uname -m` and `df -h .`.

</details>

## Opponents and baselines

- **Sine attacker.** Action at step index t is `A sin(π f t / 90)`, with A drawn uniformly from [0.8,1) and f from [−2,2). The sign of f sets direction. The formula controls action, so y accumulates the sinusoid. The code caches parameters by environment ID, redraws on missing ID or `done`, and emits zero on empty collector info. Start position and phase are fixed in this version. The report also describes random starts and a fixed-sine experiment. A stationary distribution of hidden episode parameters produces partial observability for the keeper. Deriving t from x recovers the clock alone.
- **Smurve attacker.** Version 1.0.1 of `surgebinder` generates one 92-point curve on x=[0,91], y=[0,2], starting at (0,1), with at most 50 direction changes. The policy recenters y, differences successive samples, divides by the hard-coded default v, then indexes by step. The environment clips resulting actions. The generator uses both Python’s and NumPy’s global RNGs. The policy’s own seeded generator is unused. With both globals seeded to 0, the original generator raised a ragged-array `ValueError` on both local NumPy versions. A faithful option is a separately verified, pregenerated scenario bank. Any substitute needs its own name and group approval.
- **Keeper baselines.** The configured continuous greedy keeper plays `sign(yA−yG)`, including zero at equality. The library random policy draws one seeded sequence at construction and holds each draw for a specified number of steps, reusing it across episodes. There is no random entry in the checked-in keeper config. Scope’s fresh uniform random keeper is a distinct baseline. The server examples include fresh uniform actions, fixed-gain and distance-adaptive proportional trackers, and a different cosine controller for a sinusoidal path. Use the library sine and sign tracker as the anchors. The greedy attacker’s near-tie branch indexes the observation with the batch index, making that branch batch-dependent.

[Library heuristics][heur] · [Server examples][comm] · [Pinned Smurve package][smurves]

## Original experiments and limits of the evidence

| Evidence | Finding |
|---|---|
| Report §§6–7 and Appendix A | Trivial-policy matrix reports the median of five test rewards over 100 episodes. Greedy keeper scored +1.0 against each listed attacker. Separate keeper training used sine for 20 epochs and Smurve for 75, with 10 training and 100 evaluation environments. The **best** test mean over 100 episodes for PPO was 0.96 ± 0.28 against sine and 1.0 ± 0.0 against Smurve. The sine mean implies 98% saves under the binary base reward. DDPG and TD3 each reported 1.0 on both. The prose says all reached +1 on sine, which differs from the PPO table entry. |
| Report and slides 14–21 | Same-algorithm competitive training produced oscillation or saturation. Fixed-opponent plots show separately trained keepers. A saved video named `smurve_vs_td3_on_sine` suggests a transfer demonstration. We found no systematic frozen-policy transfer table, independent training-seed uncertainty, or published SAC comparison in the supplied report or deck. |
| Repository artifacts | A sine-vs-SAC keeper checkpoint is listed. All nine tracked `saved_policies/*/log` entries are empty Git blobs. The report’s W&B project returned no project to an anonymous API query. Exact run commands, final checkpoints behind the plots, scenario seeds and raw outcome histories remain unverified. |

**Trainer defaults at this commit.** Tianshou 0.4.4 runs a shared two-policy collector. Default seed is 0, 20 epochs × 10,000 transitions per epoch, batch 64, 10 training and 100 test subprocesses, 100 episodes per test. PPO collects 10 episodes and repeats updates twice. Off-policy SAC collects 10 transitions, uses 0.1 updates per step and a 10,000-transition replay buffer. These are source defaults. Actual collection may overshoot an epoch target.

| Keeper | Configured implementation |
|---|---|
| PPO | Tianshou clipped PPO, independent Gaussian actor, separate value network, orthogonal linear initialization, 128×128 hidden sizes, joint Adam at 0.001, γ=0.99, library clip 0.2 and GAE λ=0.95. Appendix A names γ=1 for PPO. The `hidden_size` config keyword misses the constructor’s plural spelling, but its default is also 128×128. |
| SAC | Feedforward stochastic actor with twin Q critics and soft targets, 128×128 base networks, Adam 0.001 for actor and each critic, γ=1, τ=0.005, four-step targets. Automatic entropy tuning starts at α=1 with target entropy −1 and Adam 0.0003. SAC receives Gaussian noise σ=0.3. The wrapper does not forward a child exploration-noise hook. The keeper config disables recurrence. |

**Why the numbers need a new evaluation.** The trainer seeds train and test vectors from the same base seed and shares policy objects, including opponent caches keyed by environment ID. In Tianshou, episode-count collection can reset collector info while those caches survive. Both collectors request exploration noise. PPO’s library evaluation default samples actions, whereas SAC’s defaults to the mean. Callbacks reference a module-level `policy=None` while `train()` binds a local policy. With `--save`, the local checkpoint callback can also be unbound. These source-level issues limit replay of historical runs. Neither a best test score nor dispersion across episodes establishes variation across independent training seeds. [Trainer][trainer] · [Keeper config][bar] · [Policy wrappers][agents] · [Pinned Tianshou package][ts] · [Report][report] · [Artifacts][artifacts]

## Minimal stack, shared interface and cost

The legacy setup pins NumPy ≥1.17,<1.21, Tianshou 0.4.4 (Gym ≥0.15.4,<0.20), Smurves 1.0.1 and pyglet 1.5.0. It uses Gym’s four-return API, a removed classic-control renderer, W&B and a machine-specific Windows FFmpeg path. Passing declared length-one arrays directly into the original step also left length-one arrays inside both positions in a probe. Convert to scalars at the wrapper boundary. [Original setup][setup] · [Wrapper][wrapper]

**Proposal.** Use a project-local Python 3.11 virtual environment, NumPy for joint dynamics, Gymnasium for the keeper wrapper, CPU PyTorch with Stable-Baselines3 (SB3) MLP PPO/SAC, pytest and local CSV/JSON. One concrete compatibility target is SB3 2.7.1 with Gymnasium 1.2.x and Torch 2.9.x. Resolve and pin exact working wheels after approval. Record SB3’s actual optimizer, rollout/replay, discount, target length and action settings as a modern comparison. The private course PPO/SAC notebooks, HW3 SAC evaluation and imitation harnesses, and BC/IQL teaching material support this division. HW3’s discrete BC actor would need a bounded continuous output for E3. [SB3 dependency bounds][sb3] · [Gymnasium API][gym]

| Shared contract proposed for approval | Semantics |
|---|---|
| One joint transition, one goalkeeper wrapper | Preserve the tested order and double-precision internal motion. Compute both actions from the same pre-step state. Expose the joint transition to tests. Headless by default, with rendering independent of dynamics. |
| `reset(seed=..., options=...) → (obs, info)` | Clear counters and opponent history, use a controlled scenario RNG per episode, and apply the first action at t=0. Give training and evaluation separate opponent instances. |
| `step(keeper_action) → (obs, reward, terminated, truncated, info)` | Finite float32 action of shape (1,), clip to [−1,1] once and extract a scalar. Proposed observation is float32 `[xA,yA,xG,yG,θ,i+3]`, with position bounds [−1,1], θ in [0,35] for the default declared space, and encoded indicator in [0,6]. Base reward by default. A save or goal terminates. A separately imposed limit truncates only unresolved play. Record `steps`, `base_reward` and `outcome` (ongoing, save, goal, truncated), and label any shaped reward separately. |

**Machine and budget.** This arm64 Mac has an 8-core Apple M1, 16 GiB unified memory, macOS 26.3 and about 50 GiB available. The Anaconda Python 3.13.5 has NumPy 2.1.3, Torch 2.9.1 and Gymnasium 1.4.0. Framework Python 3.11.4 has NumPy 2.3.3 and Torch 2.1.0. Neither interpreter has SB3. The former Gymnasium and latter Torch fall outside the proposed SB3 release’s bounds. No packages were installed.

E1 at the proposed budget is **1.2 million training transitions** (2 methods × 3 seeds × 200,000). One headless reference probe took 0.105 s for 9,000 scalar transitions and 100 resets, excluding startup, inference, learning and evaluation. The report’s 250 s PPO/sine timing has no verified hardware or SAC counterpart. The machine is a plausible CPU target for small MLPs. Deadline feasibility depends on measuring **SAC update time and evaluation cost**. For example, 500 sine episodes at each of 20 checkpoints across six runs adds up to 5.4 million evaluation steps, plus final held-out tests. After environment approval, time one bounded pilot per method including evaluation. Project total seconds as `3 × 200,000 × (PPO seconds/transition + SAC seconds/transition)` plus separately timed evaluation when learner timings exclude it. Freeze a common affordable budget, rollout-aligned checkpoints and evaluation counts. E3 adds at most 27,000 transitions for 300 demonstrations or 135,000 for 1,500, plus optimization. Keep the December 4 E3 gate and December 5 results freeze.

## Acceptance tests before training

1. Replay the fixtures above. Check reset field order, dtype, bounds, seeded replay, cleared streak/counter/opponent state and independent scenario RNG streams.
2. Verify constant forward increments, both lateral walls, fixed keeper x, scalar conversion and clipping. Test ±0.8 exactly, just inside each threshold, reversal, streak saturation and wall reset. Check the speed used on the step *after* each transition.
3. Test contact just inside, exactly at and just outside each overlap threshold, and either side of the leading-edge goal tolerance. Verify goal priority on simultaneous contact, 0 intermediate reward, opposing base signs, and both exponential formulas on wins and losses.
4. Verify finite default episodes, true terminal versus forced truncation, valid final observation, and one counted outcome per encounter. Test each agreed baseline in the wrapper, reset the attacker between encounters, and replay scenario IDs across policies. Check observations and bounded actions with both Gymnasium and SB3 environment checkers. Run with rendering disabled.

## Group decisions and next step

| Decision | Recommendation |
|---|---|
| Fidelity and representation | Preserve the reference speed, streak, strict overlaps and goal priority. Approve six scalar fields as a documented change from 47 network inputs. Keep the signed streak internal and expose the shifted value. |
| Opponents and baselines | Use the episode-randomized reference sine law with fixed start and explicit t=0, and disclose hidden amplitude/frequency. Approve fresh uniform random and greedy-sign keepers. Decide whether to verify a separately generated, seeded Smurve bank or predeclare a distinct held-out substitute before training. |
| Rewards and comparisons | Pilot sparse reward for both methods. If the group adopts exponential training reward, apply the same k=3 mode to both, record base reward everywhere and evaluate by outcomes. Treat the report’s γ=1 and keeper config’s 0.99 as conflicting evidence. Declare the comparison discount and library settings in advance. |
| Evaluation and deadline | Freeze final checkpoints, deterministic learner actions and common scenario IDs. Use training-opponent validation for curves and reserve held-out outcomes for frozen evaluation. Report saves/(saves+goals), truncations, actual transitions, wall time and variability across three training seeds. For completed episodes verify mean base return = 2 × save rate − 1. Compare the final train-minus-held-out gap in percentage points. Cut E3 if the December 4 gate fails. |

**Handoff.** Reference transitions, published tables, local dependency conflicts and the Smurve failure were checked. Historical per-run settings, SAC performance, a working modern Smurve path and end-to-end training time remain open. After group approval, implement only the shared simulator, wrapper and agreed heuristics, then pass the acceptance tests before starting a learner pilot. No implementation or training changes are part of A1.

[ref]: https://github.com/Exploration-Lab/CS698R-Project-Penalty-Shot-Keeper-6/tree/c70199b72f7ac15f4c0ec2b45b736d41036eb08e
[report]: https://drive.google.com/file/d/1_xkMm-6JUh_VIgNew1a4vPjCpU2wdI5D/view
[slides]: https://docs.google.com/presentation/d/1IQWI3DyXmwVcbSVk2TW5AGpj2htmcwmImcwmi7AX3QY/edit
[env]: https://github.com/Exploration-Lab/CS698R-Project-Penalty-Shot-Keeper-6/blob/c70199b72f7ac15f4c0ec2b45b736d41036eb08e/gym-env/gym_env/envs/penalty_shot.py
[wrapper]: https://github.com/Exploration-Lab/CS698R-Project-Penalty-Shot-Keeper-6/blob/c70199b72f7ac15f4c0ec2b45b736d41036eb08e/utils/envs.py
[envconfig]: https://github.com/Exploration-Lab/CS698R-Project-Penalty-Shot-Keeper-6/blob/c70199b72f7ac15f4c0ec2b45b736d41036eb08e/utils/config/env.py
[heur]: https://github.com/Exploration-Lab/CS698R-Project-Penalty-Shot-Keeper-6/tree/c70199b72f7ac15f4c0ec2b45b736d41036eb08e/agents/lib_agents/trivial
[comm]: https://github.com/Exploration-Lab/CS698R-Project-Penalty-Shot-Keeper-6/tree/c70199b72f7ac15f4c0ec2b45b736d41036eb08e/agents/comm_agents
[smurves]: https://pypi.org/project/smurves/1.0.1/
[trainer]: https://github.com/Exploration-Lab/CS698R-Project-Penalty-Shot-Keeper-6/blob/c70199b72f7ac15f4c0ec2b45b736d41036eb08e/utils/train.py
[bar]: https://github.com/Exploration-Lab/CS698R-Project-Penalty-Shot-Keeper-6/blob/c70199b72f7ac15f4c0ec2b45b736d41036eb08e/utils/config/bar.py
[agents]: https://github.com/Exploration-Lab/CS698R-Project-Penalty-Shot-Keeper-6/tree/c70199b72f7ac15f4c0ec2b45b736d41036eb08e/agents
[ts]: https://pypi.org/project/tianshou/0.4.4/
[artifacts]: https://github.com/Exploration-Lab/CS698R-Project-Penalty-Shot-Keeper-6/tree/c70199b72f7ac15f4c0ec2b45b736d41036eb08e/saved_policies
[setup]: https://github.com/Exploration-Lab/CS698R-Project-Penalty-Shot-Keeper-6/blob/c70199b72f7ac15f4c0ec2b45b736d41036eb08e/setup.py
[sb3]: https://github.com/DLR-RM/stable-baselines3/blob/v2.7.1/setup.py
[gym]: https://gymnasium.farama.org/api/env/
