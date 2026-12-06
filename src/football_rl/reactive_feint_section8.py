"""Section 8 registration, guarded collection and offline readback for Reactive Feint v1."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from math import atan2, hypot, sin, sqrt
from pathlib import Path
import subprocess
import time

import numpy as np

from .config import PitchConfig
from .env import FootballEnv, REWARDS, Scenario, State, bounded_action, keeper_motion
from .evaluation import greedy, positioning_keeper, random_keeper, stationary
from .geometry import DISTANCE_SQ_ATOL, contact_fraction, field_crossing, first_event
from .reactive_feint import FeintConfig, FeintSteering, cautious_pursuit
from .reactive_feint_summary import summarize
from .reactive_feint_trace import TRACE_SIZE, iter_records, pack_transition

ROOT = Path(__file__).resolve().parents[2]
REGISTRATION = "configs/reactive_feint_v1_section8.json"
FROZEN_CONFIG = "configs/reactive_feint_v1.json"
MECHANICAL_RECEIPT = "results/reactive_feint_v1/mechanical_verification.json"
SECTION_6_HANDOFF = "results/reactive_feint_v1/REACTIVE_FEINT_HANDOFF.md"
SECTION_6 = "16e773ab01925eb00956286c7b6df9c40d170eb6"
STAGE = "section-8"
OWNER = "@assortedsphinx6"
DIAGNOSTIC_IDS = range(1_980_100_000, 1_980_100_400)
ARMS = ("A0", "A1", "A2", "A3", "A4")
KEEPERS = ("stationary", "random", "greedy", "rush", "angle-aware", "cautious")
OUTPUT = "artifacts/reactive-feint-v1/section-8-fresh-1980100000"
SOURCES = (
    REGISTRATION, FROZEN_CONFIG, "configs/m3_official.json", "pyproject.toml",
    SECTION_6_HANDOFF, MECHANICAL_RECEIPT, "src/football_rl/__init__.py",
    "src/football_rl/config.py", "src/football_rl/env.py", "src/football_rl/evaluation.py",
    "src/football_rl/geometry.py", "src/football_rl/opponents.py",
    "src/football_rl/reactive_feint.py", "src/football_rl/reactive_feint_section8.py",
    "src/football_rl/reactive_feint_summary.py", "src/football_rl/reactive_feint_trace.py",
    "tests/test_reactive_feint_section8.py", "results/r4/section8/watchdog.py",
)
VECTORS = ("attacker", "attacker_v", "keeper", "keeper_v", "ball", "ball_v")
ATOL = 1e-10
OPPOSITE_TOL = 1e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def json_bytes(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def file_digest(path):
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def planned_keys():
    return [(sid, arm, keeper) for sid in DIAGNOSTIC_IDS for arm in ARMS for keeper in KEEPERS]


def load_registration():
    registration = json.loads((ROOT / REGISTRATION).read_bytes())
    expected = {
        "stage": STAGE, "accepted_section_6_commit": SECTION_6, "feint_config": FROZEN_CONFIG,
        "scenario_id_start": DIAGNOSTIC_IDS.start,
        "scenario_id_stop_exclusive": DIAGNOSTIC_IDS.stop, "max_resets": 12000,
        "max_steps_per_reset": 160, "max_total_steps": 1_920_000,
        "order": ["scenario_id", "arm", "keeper"], "bootstrap_seed": 0x52464253,
        "bootstrap_resamples": 10_000, "induction_lag_steps": 6, "output": OUTPUT,
    }
    require(registration == expected, "Diagnostic registration differs from the fixed schedule")
    for path in (
        FROZEN_CONFIG, SECTION_6_HANDOFF, MECHANICAL_RECEIPT, "src/football_rl/env.py",
        "src/football_rl/config.py", "src/football_rl/evaluation.py", "src/football_rl/geometry.py",
        "src/football_rl/opponents.py", "src/football_rl/reactive_feint.py", "tests/test_reactive_feint.py",
    ):
        require(
            (ROOT / path).read_bytes() == git("show", f"{SECTION_6}:{path}"),
            f"Reviewed Section 6 path differs: {path}",
        )
    frozen = json.loads((ROOT / FROZEN_CONFIG).read_bytes())
    require(tuple(frozen["arms"]) == ARMS and tuple(frozen["keepers"]) == KEEPERS,
            "Incorrect registered arm or keeper order")
    pitch_path = ROOT / frozen["m3_pitch"]["path"]
    require(file_digest(pitch_path) == frozen["m3_pitch"]["sha256"], "Frozen pitch hash mismatch")
    pitch = PitchConfig(**json.loads(pitch_path.read_bytes())["pitch"])
    return registration, frozen, pitch, FeintConfig(**frozen["steering"])


def seal():
    registration, _, _, _ = load_registration()
    keys = planned_keys()
    require(len(keys) == len(set(keys)) == registration["max_resets"],
            "Duplicate or missing diagnostic assignments")
    sources = {path: file_digest(ROOT / path) for path in SOURCES}
    payload = {
        "registration": registration,
        "arms": ARMS, "keepers": KEEPERS,
        "ordered_assignments_sha256": sha256(json_bytes(keys)).hexdigest(),
        "sources_sha256": sources, "trace_bytes_per_step": TRACE_SIZE,
    }
    return {
        **payload, "seal_sha256": sha256(json_bytes(payload)).hexdigest(),
        "commit": git("rev-parse", "HEAD").decode().strip(),
    }


def validate_release(approval, manifest, output):
    """Bind the owner's recorded decision to the exact run and clean source commit."""
    require(output == ROOT / OUTPUT, f"Use the registered output path {OUTPUT}")
    require(not output.exists() and not output.is_symlink(), "The registered output already exists")
    require(output.parent.resolve() == ROOT / Path(OUTPUT).parent,
            "The registered output path may not traverse a symlink")
    required = {
        "stage": STAGE, "owner": OWNER, "decision": "approve",
        "commit": manifest["commit"], "seal_sha256": manifest["seal_sha256"], "output": OUTPUT,
    }
    require(isinstance(approval, dict) and all(approval.get(k) == v for k, v in required.items()),
            "Missing owner release or release applies to a different commit, seal or output")
    reference = approval.get("authorization_reference")
    require(isinstance(reference, str) and bool(reference.strip()),
            "Record the owner's written authorization reference")
    require(not git("status", "--porcelain", "--untracked-files=normal").strip(),
            "Diagnostic execution requires a clean worktree at the approved commit")


def checked_versions():
    from importlib.metadata import distribution
    import platform
    import sys

    require(sys.version_info[:2] == (3, 11), "Use the pinned Python 3.11 environment")
    pins = {"numpy": "2.2.6", "gymnasium": "1.2.2"}
    versions = {}
    for name, pin in pins.items():
        package = distribution(name)
        require(package.version == pin, f"Expected {name}=={pin}")
        record = package.read_text("RECORD")
        require(bool(record), f"Missing installed dependency record: {name}")
        versions[name] = {"version": pin, "record_sha256": sha256(record.encode()).hexdigest()}
    return {"python": sys.version, "python_sha256": file_digest(Path(sys.executable)),
            "platform": platform.platform(), "dependencies": versions}


def _write_json(path, value):
    with path.open("xb") as stream:
        stream.write(json_bytes(value) + b"\n")


def _require_close(observed, expected, label):
    require(np.allclose(observed, expected, rtol=0.0, atol=ATOL), label)


def _validate_transition(pre, post, action, pitch, scenario, flags, heading):
    """Audit each realized segment using the original actuator and event primitives."""
    require(type(pre.steps) is int and post.steps == pre.steps + 1
            and pre.outcome == "ongoing", "Invalid transition index or starting event")
    for which in (pre, post):
        for name in VECTORS:
            vector = getattr(which, name)
            require(vector.shape == (2,) and np.isfinite(vector).all(), f"Invalid state: {name}")
    require(action.shape == (2,) and action.dtype == np.float32 and np.isfinite(action).all()
            and np.max(np.abs(action)) <= 1.0, "Invalid keeper action")
    relative = pre.ball - pre.keeper
    overlap = float(relative @ relative) <= pitch.reach**2 + DISTANCE_SQ_ATOL
    next_time = min((pre.steps + 1) * pitch.dt, pitch.horizon)
    planned = next_time - pre.time
    require(0 < planned <= pitch.dt + ATOL, "Invalid planned interval")
    depth_ready = pitch.length - pre.ball[0] <= scenario.release_distance
    shot = pre.shot or (not overlap and (depth_ready or pre.time >= pitch.dribble_deadline))
    require(post.shot == shot, "Shot phase violates the overlap/release order")
    if overlap:
        fraction = 0.0
        outcome = "save" if shot else "interception"
        for name in VECTORS:
            _require_close(getattr(post, name), getattr(pre, name), "Starting overlap caused motion")
        require(post.target_y == pre.target_y, "Starting overlap changed the target")
    else:
        if shot:
            require(post.target_y == scenario.target_y, "Shot target differs from sampled aim")
            if pre.shot:
                expected_ball_v = pre.ball_v
            else:
                direction = np.array((pitch.length, scenario.target_y)) - pre.ball
                expected_ball_v = scenario.shot_speed * direction / np.linalg.norm(direction)
            _require_close(post.ball_v, expected_ball_v, "Shot velocity changed")
            _require_close(post.attacker, pre.attacker, "Attacker moved during flight")
            _require_close(post.attacker_v, np.zeros(2), "Attacker velocity was not frozen")
        else:
            require(post.target_y is None and post.ball_v[0] > 0, "Invalid possession state")
            _require_close(post.attacker, post.ball, "Ball detached in possession")
            _require_close(post.attacker_v, post.ball_v, "Attacker and ball velocities differ")
            _require_close(np.linalg.norm(post.ball_v), scenario.dribble_speed, "Dribble speed changed")
            _require_close(atan2(post.ball_v[1], post.ball_v[0]), heading, "Steering heading differs")
        keeper_end, keeper_v = keeper_motion(pre, bounded_action(action), pitch, planned)
        keeper_delta = keeper_end - pre.keeper
        ball_delta = post.ball_v * planned
        contact = contact_fraction(relative, ball_delta - keeper_delta, pitch.reach)
        crossing = field_crossing(pre.ball, ball_delta, pitch, post.target_y)
        fraction, outcome = first_event(contact, crossing, shot)
        ball_end = crossing[2] if outcome in ("goal", "miss") else pre.ball + fraction * ball_delta
        _require_close(post.ball, ball_end, "Ball endpoint differs from realized segment")
        _require_close(post.keeper, pre.keeper + fraction * keeper_delta, "Keeper endpoint differs")
        velocity = keeper_v if fraction == 1 else keeper_delta / planned
        _require_close(post.keeper_v, velocity, "Keeper momentum differs from original actuator")
        if outcome == "ongoing" and next_time >= pitch.horizon:
            outcome = "truncated"
    terminated, truncated = flags
    require(post.outcome == outcome and terminated == (outcome not in ("ongoing", "truncated"))
            and truncated == (outcome == "truncated"), "Terminal outcome or flags mismatch")
    elapsed = post.time - pre.time
    _require_close(elapsed, planned * fraction, "Elapsed fraction mismatch")
    require(abs(post.ball[1]) <= pitch.half_width + ATOL
            and -ATOL <= post.ball[0] <= pitch.length + ATOL,
            "Ball endpoint outside the legal pitch")
    if not overlap and not shot:
        require(np.linalg.norm(post.ball_v - pre.ball_v) <= 8 * planned + ATOL,
                "Attacker acceleration exceeded the registered cap")
    return fraction


def _milestone(state, heading):
    return {
        "step": state.steps, "time_s": state.time, "heading_rad": heading,
        "ball_m": state.ball.tolist(), "keeper_m": state.keeper.tolist(),
        "keeper_v_m_s": state.keeper_v.tolist(), "ball_v_m_s": state.ball_v.tolist(),
    }


def _minimum_gap(pre, post):
    start = pre.ball - pre.keeper
    delta = (post.ball - post.keeper) - start
    speed_sq = float(delta @ delta)
    fraction = np.clip(-float(start @ delta) / speed_sq, 0, 1) if speed_sq else 0.0
    return float(np.linalg.norm(start + fraction * delta))


def _cut_guards(steering, pre):
    """Record why a live A4 commitment check was unavailable on the pre-step state."""
    cfg, pitch, scenario = steering.config, steering.pitch, steering.scenario
    sign = steering.bait_sign
    gap = pre.keeper - pre.ball
    distance = hypot(*gap)
    if gap[0] <= 0:
        return "pass"
    if pre.steps - steering.bait_step >= cfg.expiry_age_steps:
        return "expiry"
    if sign * steering.heading < cfg.min_bait_heading_rad:
        return "bait_heading"
    if (sign * pre.keeper_v[1] < cfg.min_lateral_keeper_m_s
        or sign * (pre.keeper_v[1] - steering.bait_keeper_v[1]) < cfg.min_lateral_increment_m_s):
        return "no_commitment"
    remaining = min((pitch.length - pre.ball[0] - scenario.release_distance) / scenario.dribble_speed,
                    pitch.dribble_deadline - pre.time)
    closing = float(gap @ (pre.ball_v - pre.keeper_v)) / distance
    if remaining < cfg.cut_min_time_s or (closing > 0 and (distance - pitch.reach) / closing
                                        < cfg.cut_min_time_s):
        return "time_guard"
    if not steering._eligible(tuple(pre.ball), tuple(pre.ball_v), tuple(pre.keeper),
                              tuple(pre.keeper_v), pre.time, reactive=True):
        return "other_geometry_guard"
    return "eligible"


def _caps(obs, rush_action, cautious_action, pitch):
    # Use the original observation scaling and ordering to attribute each binding cap.
    scale = np.array([pitch.length, pitch.half_width])
    distance = np.linalg.norm(obs[8:10] * scale - obs[4:6] * scale)
    request = rush_action.astype(float) * pitch.keeper_speed
    speed = np.linalg.norm(request)
    radial = sqrt(2 * pitch.keeper_accel * max(distance - pitch.reach, 0))
    radial_hit = speed > radial
    if radial_hit:
        request *= radial / speed
    lateral = sqrt(2 * pitch.keeper_accel * pitch.reach)
    lateral_hit = abs(request[1]) > lateral
    request[1] = np.clip(request[1], -lateral, lateral)
    require(np.array_equal(cautious_action, (request / pitch.keeper_speed).astype(np.float32)),
            "Cautious action differs from the accepted cap rule")
    return radial_hit, lateral_hit


def _induction(a0_frames, a1_frames, bait, sign, lag):
    if bait is None:
        return {"availability": "no_bait"}
    onset = bait["step"]
    landmark = onset + lag
    for k in range(onset + 1):
        a0, control_action = a0_frames[k]
        a1, bait_action = a1_frames[k]
        require(a0.time == a1.time and all(np.array_equal(getattr(a0, name), getattr(a1, name))
                                          for name in VECTORS), "A0/A1 prefix differs before bait")
        require(np.array_equal(control_action, bait_action), "A0/A1 keeper action prefix differs")

    def status(frames):
        if landmark >= len(frames) - 1:
            state = frames[-1][0]
            # After release, reaching a goal or save also consumes the possession landmark.
            if state.shot:
                return "early_release"
            return "early_" + state.outcome
        state = frames[landmark][0]
        return "early_release" if state.shot else "available"

    a0_status, a1_status = status(a0_frames), status(a1_frames)
    available = {
        (True, True): "available", (True, False): "a1_unavailable",
        (False, True): "a0_unavailable", (False, False): "both_unavailable",
    }
    label = available[(a0_status == "available", a1_status == "available")]
    result = dict(availability=label, onset_step=onset, landmark_step=landmark,
                  a0_status=a0_status, a1_status=a1_status)
    if label == "available":
        a0, a1 = a0_frames[landmark][0], a1_frames[landmark][0]
        require(a0.time == a1.time, "A0/A1 induction landmark clocks differ")
        start0 = float(a0_frames[onset][0].keeper_v[1])
        start1 = float(a1_frames[onset][0].keeper_v[1])
        increment0 = float(sign * (a0.keeper_v[1] - start0))
        increment1 = float(sign * (a1.keeper_v[1] - start1))
        result.update(
            onset_signed_lateral_difference_m_s=sign * (start1 - start0),
            landmark_time_s=a0.time, signed_a0_increment_m_s=increment0,
            signed_a1_increment_m_s=increment1,
            signed_lateral_difference_m_s=float(sign * (a1.keeper_v[1] - a0.keeper_v[1])),
            signed_increment_difference_m_s=increment1 - increment0,
        )
    return result


def _keeper(name, pitch, frozen, sid):
    if name == "stationary":
        return stationary
    if name == "random":
        return random_keeper(frozen["random_keeper_seed"], sid)
    if name == "greedy":
        return greedy(pitch)
    if name == "cautious":
        return cautious_pursuit(pitch)
    return positioning_keeper(pitch, "rush" if name == "rush" else "angle")


class CollectionJournal:
    """Apply attempt limits before calls and retain the active state on failure."""

    def __init__(self, registration, keys, trace, ledger, attempts):
        self.registration = registration
        self.keys = keys
        self.trace, self.ledger, self.attempts = trace, ledger, attempts
        self.resets = self.steps = self.episode_steps = 0
        self.pending = None

    def emit(self, file, row):
        file.write(json_bytes(row) + b"\n")
        file.flush()

    def start(self, key):
        require(self.pending is None, "Previous assignment did not finish")
        require(self.resets < self.registration["max_resets"]
                and self.resets < len(self.keys) and key == self.keys[self.resets]
                and type(key[0]) is int and key[0] in DIAGNOSTIC_IDS,
                "Assignment is forbidden, repeated or out of order")
        self.pending = {"key": key, "phase": "env_construction"}
        self.episode_steps = 0
        self.emit(self.attempts, {"event": "assignment_attempt", "key": key, "trace_offset": self.trace.tell()})

    def reset(self, env, sid):
        require(self.pending is not None and env.bank is None and self.pending["key"][0] == sid
                and self.pending["phase"] == "env_construction", "Reset without an assigned ID")
        self.resets += 1
        self.pending["phase"] = "reset"
        return env.reset(options={"scenario_id": sid})

    def step(self, env, action):
        require(self.pending is not None and env.bank is None and env.scenario_id == self.pending["key"][0]
                and self.pending["phase"] in ("reset", "step")
                and self.episode_steps < self.registration["max_steps_per_reset"]
                and self.steps < self.registration["max_total_steps"],
                "Step outside assignment or budget")
        self.steps += 1
        self.episode_steps += 1
        self.pending.pop("post", None)
        self.pending.update(phase="step", pre=state_dict(env.state), action=action.tolist())
        return env.step(action)

    def finish(self, row):
        self.trace.flush()
        self.emit(self.ledger, row)
        self.emit(self.attempts, {"event": "assignment_complete", "key": self.pending["key"],
                                  "steps": self.episode_steps, "total_steps": self.steps})
        self.pending = None


def state_dict(state):
    return {key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in vars(state).items()}


def _encounter(key, journal, pitch, frozen, config, seal_hash, common_scenario, induction_controls):
    sid, arm, keeper = key
    journal.start(key)
    env = FootballEnv(
        pitch, opponent="direct",
        possession_steering_factory=(
            None if arm == "A0" else lambda scenario_id, scenario: FeintSteering(
                arm, scenario_id, scenario, pitch, config,
            )
        ),
    )
    obs, info = journal.reset(env, sid)
    require(env.observation_space.contains(obs) and info["scenario_id"] == sid
            and info["opponent_id"] == "direct", "Invalid reset observation or scenario")
    scenario = env.scenario
    physical = asdict(scenario)
    if common_scenario is None:
        common_scenario = physical
    require(physical == common_scenario, "Paired scenario draws differ")
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([sid, config.bait_seed_tag])))
    bait_sign = 2 * int(rng.integers(0, 2)) - 1
    steering = env.possession_steering
    require(steering is None or steering.bait_sign == bait_sign, "Paired bait sign differs")
    action_for = _keeper(keeper, pitch, frozen, sid)
    rush = positioning_keeper(pitch, "rush") if keeper == "cautious" else None
    frames = []
    row = {
        "stage": STAGE, "sid": sid, "arm": arm, "keeper": keeper, "intent": arm, "scenario": physical,
        "seal_sha256": seal_hash, "pitch_config_sha256": frozen["m3_pitch"]["sha256"],
        "seeds": {"physical": sid, "bait_tag": config.bait_seed_tag,
                  "random_keeper": frozen["random_keeper_seed"] if keeper == "random" else None},
        "bait_sign": bait_sign, "decision_sign": None, "bait": None, "switch": None,
        "lock": None, "first_opposite": None, "full_target": None, "release": None,
        "opposite_duration_s": 0.0, "opposite_displacement_m": 0.0, "net_signed_displacement_m": None,
        "fractional_opposite_segments": 0, "cautious_radial_cap_steps": 0,
        "cautious_lateral_cap_steps": 0, "possession_steps": 0, "dribble_motion_steps": 0,
        "a4_guard_counts": {}, "induction": None, "trace_offset": journal.trace.tell(),
    }
    min_gap = float("inf")
    while env.state.outcome == "ongoing":
        pre = env.state
        pre_heading = steering.heading if steering is not None else 0.0
        pre_mode = steering.mode if steering is not None else "approach"
        action = action_for(obs)
        require(env.action_space.contains(action), "Invalid policy action before step")
        if arm in ("A0", "A1"):
            frames.append((pre, action.copy()))
        if not pre.shot:
            row["possession_steps"] += 1  # possession observations submitted to keeper
            if rush is not None:
                radial, lateral = _caps(obs, rush(obs), action, pitch)
                row["cautious_radial_cap_steps"] += int(radial)
                row["cautious_lateral_cap_steps"] += int(lateral)
        guard = (_cut_guards(steering, pre) if arm == "A4" and pre_mode == "bait"
                 and not pre.shot else None)
        obs, reward, terminated, truncated, info = journal.step(env, action)
        post = env.state
        journal.pending["post"] = state_dict(post)
        heading = steering.heading if steering is not None else 0.0
        mode = steering.mode if steering is not None else "approach"
        require(env.observation_space.contains(obs) and info["scenario_id"] == sid
                and info["steps"] == post.steps and info["outcome"] == post.outcome
                and info["shot"] == post.shot and info["time"] == post.time
                and reward == info["base_reward"] == REWARDS[post.outcome],
                "Invalid transition observation, reward or info")
        fraction = _validate_transition(pre, post, action, pitch, scenario, (terminated, truncated), heading)
        if post.outcome != "ongoing":
            _require_close(info["event_fraction"], fraction, "Terminal fraction differs")
        if not post.shot and fraction > 0:
            row["dribble_motion_steps"] += 1
            require(abs(heading) <= config.heading_rad + ATOL
                    and abs(heading - pre_heading) <= min(config.max_turn_rad_s,
                        config.max_attacker_accel_m_s2 / scenario.dribble_speed) * pitch.dt + ATOL,
                    "Attacker exceeded heading or turn cap")
            if row["bait"] is not None or mode in ("bait", "reverse"):
                bound = (abs(post.ball[1]) + scenario.dribble_speed * sin(config.heading_rad)
                         * (pitch.dribble_deadline - post.time))
                require(bound <= config.wall_limit_m + ATOL, "Registered wall guard violated")
        if guard is not None and not post.shot and fraction > 0:
            counts = row["a4_guard_counts"]
            counts[guard] = counts.get(guard, 0) + 1
        if steering is not None:
            if steering.bait_step == pre.steps and row["bait"] is None:
                row["bait"] = _milestone(pre, pre_heading)
            if steering.switch_step == pre.steps and row["switch"] is None:
                row["switch"] = _milestone(pre, pre_heading)
                row["decision_sign"] = steering.cut_sign
                row["net_signed_displacement_m"] = 0.0
            if steering.lock_reason and row["lock"] is None:
                row["lock"] = {**_milestone(pre, pre_heading), "reason": steering.lock_reason}
        if not pre.shot and post.shot:
            row["release"] = {**_milestone(pre, pre_heading), "target_y_m": post.target_y,
                              "depth_m": pitch.length - float(pre.ball[0])}
        if row["switch"] is not None and not post.shot:
            cut_sign = row["decision_sign"]
            displacement = float(cut_sign * (post.ball[1] - pre.ball[1]))
            row["net_signed_displacement_m"] += displacement
            elapsed = post.time - pre.time
            if elapsed > OPPOSITE_TOL and cut_sign * heading > OPPOSITE_TOL:
                if row["first_opposite"] is None:
                    row["first_opposite"] = _milestone(pre, heading)
                row["opposite_duration_s"] += elapsed
                row["opposite_displacement_m"] += displacement
                row["fractional_opposite_segments"] += int(fraction < 1.0)
                if row["full_target"] is None and heading == steering.target:
                    row["full_target"] = _milestone(pre, heading)
        min_gap = min(min_gap, _minimum_gap(pre, post))
        journal.trace.write(pack_transition(pre, post, pre_mode, mode, pre_heading, heading,
                                            action, terminated, truncated))
    terminal = env.state
    if arm in ("A0", "A1"):
        frames.append((terminal, None))
        if arm == "A0":
            induction_controls[keeper] = frames
        else:
            row["induction"] = _induction(induction_controls.pop(keeper), frames, row["bait"],
                                           bait_sign, journal.registration["induction_lag_steps"])
    if row["lock"] is not None and row["switch"] is None:
        interruption = row["lock"]["reason"]
    elif row["switch"] is not None and row["full_target"] is not None:
        interruption = "full_target_attained"
    elif row["release"] is not None:
        interruption = "mandatory_release"
    elif terminal.outcome in ("interception", "save"):
        interruption = "starting_contact" if fraction == 0.0 else "swept_contact"
    else:
        interruption = terminal.outcome
    row.update(
        outcome=terminal.outcome, steps=journal.episode_steps, terminated=terminated,
        truncated=truncated, terminal_shot=terminal.shot, reward=reward, terminal_time_s=terminal.time,
        interruption=interruption, terminal_event_fraction=fraction, minimum_swept_gap_m=min_gap,
        trace_bytes=journal.trace.tell() - row["trace_offset"],
    )
    require(row["trace_bytes"] == TRACE_SIZE * row["steps"], "Trace byte count mismatch")
    journal.finish(row)
    return row, common_scenario


def collect(approval_path, output):
    manifest = seal()
    registration, frozen, pitch, config = load_registration()
    approval = json.loads(approval_path.read_bytes())
    validate_release(approval, manifest, output)
    runtime = checked_versions()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir()
    start = time.perf_counter()
    _write_json(output / "manifest.json", {**manifest, "approval": approval, "runtime": runtime})
    rows = []
    with (
        (output / "transitions.bin").open("xb") as trace,
        (output / "episodes.jsonl").open("xb") as ledger,
        (output / "attempts.jsonl").open("xb") as attempts,
    ):
        keys = planned_keys()
        journal = CollectionJournal(registration, keys, trace, ledger, attempts)
        try:
            last_sid = common_scenario = None
            controls = {}
            for key in keys:
                if key[0] != last_sid:
                    require(not controls, "Missing matched A1 trajectory")
                    last_sid, common_scenario = key[0], None
                row, common_scenario = _encounter(
                    key, journal, pitch, frozen, config, manifest["seal_sha256"], common_scenario, controls,
                )
                rows.append(row)
            require(not controls and journal.resets == len(keys) == len(rows) and
                    journal.steps == sum(row["steps"] for row in rows), "Incomplete diagnostic ledger")
            summary = _summarize(rows, registration)
            _write_json(output / "summary.json", summary)
        except BaseException as exc:
            _write_json(output / "failure.json", {
                "error": repr(exc), "pending": journal.pending, "completed": len(rows),
                "reset_attempts": journal.resets, "step_attempts": journal.steps,
                "elapsed_s": time.perf_counter() - start,
            })
            raise
    _write_json(output / "completed.json", {
        "reset_attempts": journal.resets, "step_attempts": journal.steps,
        "elapsed_s": time.perf_counter() - start,
        "file_sha256": {name: file_digest(output / name) for name in (
            "manifest.json", "episodes.jsonl", "transitions.bin", "attempts.jsonl", "summary.json",
        )},
    })
    return summary


def _summarize(rows, registration):
    result = summarize(rows, DIAGNOSTIC_IDS, ARMS, KEEPERS,
                     bootstrap_seed=registration["bootstrap_seed"],
                     resamples=registration["bootstrap_resamples"])
    activation = result["activation"]
    criteria = activation["criteria"]
    del criteria["registered_200_scenario_population_size"]
    criteria["registered_400_scenario_population_size"] = len(DIAGNOSTIC_IDS) == 400
    activation["passed_registered_checks"] = all(criteria.values())
    activation["scaled_descriptive_checks"] = {
        "at_least_80_baits_each": min(activation["a4_bait_counts"].values()) >= 80,
        "at_least_40_switches_one_keeper": max(activation["a4_switch_counts"].values()) >= 40,
        "half_switches_realize_opposite_motion": criteria["a4_opposite_segment_in_at_least_half_pooled_switches"],
    }
    return result



def _read_jsonl(path):
    with path.open("rb") as source:
        for line in source:
            yield json.loads(line)


def _unpack_states(item, scenario):
    pre = State(*item["pre_vectors"], shot=item["pre_shot"], time=item["time"],
                steps=item["step"], target_y=scenario.target_y if item["pre_shot"] else None)
    post = State(*item["post_vectors"], shot=item["post_shot"], time=item["time"] + item["elapsed"],
                 steps=item["step"] + 1, outcome=item["outcome"],
                 target_y=scenario.target_y if item["post_shot"] else None)
    return pre, post


def _validate_trace(trace, row, pitch, config, scales=None):
    """Reconcile the ledger against recorded motion without resetting a simulator."""
    scenario = Scenario(**row["scenario"])
    require(trace.tell() == row["trace_offset"] and row["trace_bytes"] == TRACE_SIZE * row["steps"],
            "Incorrect trace offset or byte count")
    frames = []
    min_gap = float("inf")
    prev_post = None
    bait = switch = release = first_opposite = full_target = None
    net = duration = displacement = 0.0
    fractional = possession = radial = lateral = 0
    rush = positioning_keeper(pitch, "rush") if row["keeper"] == "cautious" else None
    for k, item in enumerate(iter_records(trace, row["steps"])):
        pre, post = _unpack_states(item, scenario)
        require(pre.steps == k, "Trace step sequence has a gap")
        if prev_post is not None:
            require(prev_post.outcome == "ongoing" and prev_post.shot == pre.shot,
                    "Trace ended before its final row or phase changed between records")
            _require_close(pre.time, prev_post.time, "Trace clock continuity")
            for name in VECTORS:
                require(np.array_equal(getattr(pre, name), getattr(prev_post, name)),
                        f"Trace continuity error: {name}")
        else:
            require(pre.steps == 0 and pre.time == 0 and not pre.shot, "Incorrect reset trace")
            require(
                np.array_equal(pre.attacker, (scenario.start_x, scenario.start_y))
                and np.array_equal(pre.ball, pre.attacker)
                and np.array_equal(pre.ball_v, (scenario.dribble_speed, 0.0))
                and np.array_equal(pre.attacker_v, pre.ball_v)
                and np.array_equal(pre.keeper, pitch.keeper_start)
                and np.array_equal(pre.keeper_v, (0.0, 0.0)),
                "Initial positions or velocities differ from the paired scenario",
            )
        fraction = _validate_transition(pre, post, item["action"], pitch, scenario,
                                        (item["terminated"], item["truncated"]), item["heading"])
        if rush is not None:
            require(scales is not None, "Cautious readback needs the frozen observation scales")
            obs = (np.r_[item["pre_vectors"].reshape(-1), pre.shot, pre.time] / scales).astype(np.float32)
            rush_action = rush(obs)
            if pre.shot:
                require(np.array_equal(item["action"], rush_action), "Cautious changed the Rush flight request")
            else:
                radial_hit, lateral_hit = _caps(obs, rush_action, item["action"], pitch)
                radial += int(radial_hit)
                lateral += int(lateral_hit)
        possession += int(not pre.shot)
        if item["pre_mode"] == "approach" and item["post_mode"] == "bait":
            require(bait is None, "Multiple bait onsets")
            bait = k
        if item["pre_mode"] != "reverse" and item["post_mode"] == "reverse":
            require(switch is None, "Multiple switches")
            switch = k
        if not pre.shot and post.shot:
            require(release is None, "Multiple shot releases")
            release = k
            witness = {**_milestone(pre, item["pre_heading"]), "target_y_m": post.target_y,
                       "depth_m": pitch.length - float(pre.ball[0])}
            require(witness == row["release"], "Release geometry differs from recorded trace")
        if switch is not None and not post.shot:
            sign = row["decision_sign"]
            require(sign in (-1, 1), "Missing reversal direction")
            signed = float(sign * (post.ball[1] - pre.ball[1]))
            net += signed
            if item["elapsed"] > OPPOSITE_TOL and sign * item["heading"] > OPPOSITE_TOL:
                if first_opposite is None:
                    first_opposite = k
                duration += item["elapsed"]
                displacement += signed
                fractional += int(fraction < 1.0)
                if full_target is None and sign * item["heading"] == config.heading_rad:
                    full_target = k
        min_gap = min(min_gap, _minimum_gap(pre, post))
        frames.append((pre, item["action"]))
        prev_post = post
    for name, expected in dict(bait=bait, switch=switch, release=release,
                               first_opposite=first_opposite, full_target=full_target).items():
        value = None if row[name] is None else row[name]["step"]
        require(value == expected, f"Ledger and trace disagree on {name}")
    if switch is None:
        require(row["net_signed_displacement_m"] is None, "No-switch displacement must be null")
    else:
        _require_close(row["net_signed_displacement_m"], net, "Net signed displacement mismatch")
    _require_close(row["opposite_duration_s"], duration, "Opposite duration mismatch")
    _require_close(row["opposite_displacement_m"], displacement, "Opposite displacement mismatch")
    _require_close(row["minimum_swept_gap_m"], min_gap, "Minimum swept gap mismatch")
    _require_close(row["terminal_time_s"], post.time, "Terminal clock mismatch")
    _require_close(row["terminal_event_fraction"], fraction, "Terminal event fraction mismatch")
    require((row["possession_steps"], row["cautious_radial_cap_steps"], row["cautious_lateral_cap_steps"])
            == (possession, radial, lateral), "Possession or cautious cap counts mismatch")
    require(row["fractional_opposite_segments"] == fractional
            and row["outcome"] == post.outcome and row["reward"] == REWARDS[post.outcome]
            and row["terminal_shot"] == post.shot and post.outcome != "ongoing"
            and (row["terminated"], row["truncated"]) == (item["terminated"], item["truncated"]),
            "Ledger outcome, phase, flags or fractional segments mismatch")
    frames.append((post, None))
    return frames


def verify(output):
    current = seal()
    registration, frozen, pitch, config = load_registration()
    require(not (output / "failure.json").exists(), "Incomplete diagnostic; retain the failure state")
    completed = json.loads((output / "completed.json").read_bytes())
    require(set(completed["file_sha256"]) == {
        "manifest.json", "episodes.jsonl", "transitions.bin", "attempts.jsonl", "summary.json",
    }, "Completed file manifest differs from the registered run")
    for name, digest in completed["file_sha256"].items():
        require(file_digest(output / name) == digest, f"Recorded artifact digest mismatch: {name}")
    manifest = json.loads((output / "manifest.json").read_bytes())
    require(manifest["seal_sha256"] == current["seal_sha256"], "Source seal differs from the run")
    require(manifest["registration"] == registration
            and manifest["ordered_assignments_sha256"] == current["ordered_assignments_sha256"],
            "Run uses different registered assignments")
    rows = list(_read_jsonl(output / "episodes.jsonl"))
    keys = planned_keys()
    scales = np.array(json.loads((ROOT / frozen["m3_pitch"]["path"]).read_bytes())["observation"]["scales"])
    require([(r["sid"], r["arm"], r["keeper"]) for r in rows] == keys,
            "Ledger is incomplete, out of order or includes unassigned episodes")
    attempts = list(_read_jsonl(output / "attempts.jsonl"))
    require(len(attempts) == 2 * len(keys), "Attempt journal does not cover the complete run")
    with (output / "transitions.bin").open("rb") as trace:
        controls = {}
        last_sid = common_scenario = None
        total_steps = 0
        for i, (key, row) in enumerate(zip(keys, rows, strict=True)):
            sid, arm, keeper = key
            require(row["stage"] == STAGE and row["seal_sha256"] == current["seal_sha256"]
                    and row["pitch_config_sha256"] == frozen["m3_pitch"]["sha256"],
                    "Ledger row has mismatched provenance")
            if sid != last_sid:
                require(not controls, "Unpaired induction frames")
                last_sid, common_scenario = sid, row["scenario"]
            require(row["scenario"] == common_scenario, "Scenario differs within a matched ID")
            frames = _validate_trace(trace, row, pitch, config, scales)
            if arm == "A0":
                controls[keeper] = frames
            if arm == "A1":
                induction = _induction(controls.pop(keeper), frames, row["bait"], row["bait_sign"],
                                       registration["induction_lag_steps"])
                require(induction == row["induction"], "Induction results differ from recorded trace")
            total_steps += row["steps"]
            require(
                attempts[2 * i] == dict(event="assignment_attempt", key=list(key),
                                        trace_offset=row["trace_offset"])
                and attempts[2 * i + 1] == dict(event="assignment_complete", key=list(key),
                                               steps=row["steps"], total_steps=total_steps),
                "Attempt and completion journal do not reconcile",
            )
        require(not trace.read(1) and not controls, "Extra trace data or unmatched controls")
    require(completed["reset_attempts"] == len(keys) and completed["step_attempts"] == total_steps
            and total_steps <= registration["max_total_steps"], "Run budget receipt mismatch")
    summary = _summarize(rows, registration)
    require(summary == json.loads((output / "summary.json").read_bytes()),
            "Readback summary differs from run summary")
    return {
        "stage": STAGE, "seal_sha256": current["seal_sha256"], "assignments": len(keys),
        "verified_transitions": total_steps, "verified_summary": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "collect", "verify"))
    parser.add_argument("--stage", required=True, choices=(STAGE,))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--approval", type=Path)
    args = parser.parse_args()
    if args.mode == "plan":
        if args.output is not None or args.approval is not None:
            parser.error("Plan is an offline registration check and takes no output or approval")
        result = seal()
    elif args.mode == "collect":
        if args.approval is None or args.output is None:
            parser.error("Collection requires an owner approval record and explicit output path")
        result = collect(args.approval, args.output.absolute())
    else:
        if args.output is None or args.approval is not None:
            parser.error("Verification requires a completed output path")
        result = verify(args.output)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
