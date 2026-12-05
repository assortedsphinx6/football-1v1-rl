"""Registered Section 6 fixtures. Every simulator call passes the same attempt guard."""

from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import numpy as np
import pytest

from football_rl import FootballEnv, PitchConfig
from football_rl.env import Scenario, State
from football_rl.evaluation import positioning_keeper, random_keeper
from football_rl.reactive_feint import FeintConfig, FeintSteering, cautious_pursuit


ROOT = Path(__file__).resolve().parents[1]
M3_SOURCE = "615b96c9e4b75461eeb52b90728ebf2f0b1f9fe7"
RESET_CAPS = {
    "test_default_parity_and_contract": 7,
    "test_seeded_reset_mirror_and_shared_prefix": 8,
    "test_bait_and_reversal_clock": 0,
    "test_motion_wall_and_partial_segment": 3,
    "test_release_and_event_order": 6,
}
GEOMETRY_NODE = "tests/test_geometry.py::test_swept_disc"
ZERO = np.zeros(2, dtype=np.float32)


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot encode {type(value)}")


def _m3_environment(destination):
    source = subprocess.check_output(
        ["git", "show", f"{M3_SOURCE}:src/football_rl/env.py"], cwd=ROOT
    )
    destination.write_bytes(source)
    module = ModuleType("football_rl._feint_m3_reference")
    sys.modules[module.__name__] = module
    exec(compile(source, str(destination), "exec"), module.__dict__)
    return module.FootballEnv


class MechanicalBudget:
    def __init__(self, run_dir, nodeids):
        self.run_dir = run_dir
        self.nodeids = nodeids
        self.active_node = None
        self.resets = Counter()
        self.steps = Counter()
        self.episodes = {}
        self.attempted_episodes = []
        self.observed = []
        self.reports = {}
        self.rejections = 0
        registration = json.loads((ROOT / "configs/reactive_feint_v1.json").read_bytes())
        registered = registration["mechanical_fixtures"]
        assert registered == {
            "scenario_id_start": 940002000,
            "scenario_id_stop_exclusive": 940002012,
            "max_resets": 24,
            "max_steps_per_reset": 160,
            "max_total_steps": 3840,
        }
        self.limits = registered
        self.config = FeintConfig(**registration["steering"])
        pitch_source = (ROOT / registration["m3_pitch"]["path"]).read_bytes()
        assert sha256(pitch_source).hexdigest() == registration["m3_pitch"]["sha256"]
        self.pitch = PitchConfig(**json.loads(pitch_source)["pitch"])
        self.reference_env = _m3_environment(run_dir / "m3_env.py")
        self.journal = (run_dir / "attempts.jsonl").open("x")
        self._log("collection", nodeids=nodeids, limits=self.limits)
        self._log("case_start", nodeid=nodeids[0])

    def _log(self, event, **values):
        record = dict(event=event, **values)
        self.journal.write(json.dumps(record, default=_json_default, allow_nan=False) + "\n")
        self.journal.flush()

    def _reject(self, reason):
        self.rejections += 1
        self._log("rejected", node=self.active_node, reason=reason)
        raise AssertionError(reason)

    def install(self, patch):
        for cls in (FootballEnv, self.reference_env):
            patch.setattr(cls, "reset", self._guard_reset(cls.reset))
            patch.setattr(cls, "step", self._guard_step(cls.step))

    def _guard_reset(self, reset):
        def guarded(env, *, seed=None, options=None):
            sid = (options or {}).get("scenario_id")
            node = self.active_node
            if env.bank is not None or type(sid) is not int or not (
                self.limits["scenario_id_start"] <= sid < self.limits["scenario_id_stop_exclusive"]
            ):
                self._reject("Require a registered mechanical fixture ID and no bank")
            if node not in RESET_CAPS or (
                self.resets[node] >= RESET_CAPS[node]
                or len(self.attempted_episodes) >= self.limits["max_resets"]
            ):
                self._reject("Mechanical fixture reset budget exceeded")
            self.resets[node] += 1
            episode = dict(index=len(self.attempted_episodes) + 1, sid=sid, node=node, step_count=0)
            self.attempted_episodes.append(episode)
            self.episodes[env] = episode
            self._log("reset_attempt", episode=episode, opponent=env.fixed_opponent)
            try:
                obs, info = reset(env, seed=seed, options=options)
            except BaseException as exc:
                self._log("reset_error", episode=episode, error=repr(exc))
                raise
            self._log("reset_result", episode=episode, scenario=asdict(env.scenario),
                      state=asdict(env.state), info=info, observation=obs)
            return obs, info
        return guarded

    def _guard_step(self, step):
        def guarded(env, action):
            episode = self.episodes.get(env)
            node = self.active_node
            if episode is None or episode["node"] != node or env.bank is not None or (
                episode["sid"] != env.scenario_id
            ):
                self._reject("Step requires a reset in the active mechanical fixture node")
            if (episode["step_count"] >= self.limits["max_steps_per_reset"]
                    or sum(self.steps.values()) >= self.limits["max_total_steps"]):
                self._reject("Mechanical fixture transition budget exceeded")
            self.steps[node] += 1
            episode["step_count"] += 1
            self._log("step_attempt", episode=episode, action=action, state=asdict(env.state))
            try:
                result = step(env, action)
            except BaseException as exc:
                self._log("step_error", episode=episode, error=repr(exc))
                raise
            self._log("step_result", episode=episode, state=asdict(env.state),
                      reward=result[1], terminated=result[2], truncated=result[3], info=result[4])
            return result
        return guarded

    def env(self, arm="A0", **kwargs):
        if arm != "A0":
            kwargs["possession_steering_factory"] = lambda sid, scenario: FeintSteering(
                arm, sid, scenario, self.pitch, self.config
            )
        return FootballEnv(self.pitch, **kwargs)

    def reset(self, env, sid):
        return env.reset(options={"scenario_id": sid})

    def step(self, env, action):
        return env.step(action)

    def record(self, label, **values):
        row = dict(node=self.active_node, label=label, **values)
        self.observed.append(row)
        self._log("observed", **row)

    def pytest_runtest_logstart(self, nodeid):
        self._log("case_start", nodeid=nodeid)

    def pytest_runtest_logreport(self, report):
        status = dict(phase=report.when, outcome=report.outcome)
        if report.failed or report.skipped:
            status["details"] = report.longreprtext
        self.reports.setdefault(report.nodeid, []).append(status)
        self._log("case_report", nodeid=report.nodeid, **status)

    def pytest_sessionfinish(self, exitstatus):
        self._log("session_end", exitstatus=int(exitstatus))
        self.journal.close()
        (self.run_dir / "observations.json").write_text(json.dumps({
            "exitstatus": int(exitstatus),
            "limits": self.limits,
            "reset_caps_by_node": RESET_CAPS,
            "attempted_resets": sum(self.resets.values()),
            "attempted_steps": sum(self.steps.values()),
            "resets_by_node": self.resets,
            "steps_by_node": self.steps,
            "max_steps_in_one_reset": max(
                (row["step_count"] for row in self.attempted_episodes), default=0
            ),
            "fixture_ids": sorted({row["sid"] for row in self.attempted_episodes}),
            "rejected_attempts": self.rejections,
            "collected": self.nodeids,
            "reports": self.reports,
            "unrun": [node for node in self.nodeids if node not in self.reports],
            "observations": self.observed,
        }, indent=2, default=_json_default, allow_nan=False) + "\n")


@pytest.fixture(scope="session")
def _mechanical_budget(request):
    if "RFV1_RUN_DIR" not in os.environ:
        pytest.skip("Section 6 mechanical fixtures require the registered bounded invocation")
    items = [item.nodeid for item in request.session.items]
    registered = [
        f"tests/test_reactive_feint.py::{name}" for name in RESET_CAPS
    ]
    assert items[:5] == registered and len(items) == 15
    assert all(node.startswith(GEOMETRY_NODE + "[") for node in items[5:])
    run_dir = Path(os.environ["RFV1_RUN_DIR"]).resolve()
    assert run_dir.parent == (ROOT / "artifacts/reactive-feint-v1").resolve()
    assert run_dir.is_dir()
    fixture = MechanicalBudget(run_dir, items)
    request.config.pluginmanager.register(fixture, name="reactive-feint-mechanical-budget")
    with pytest.MonkeyPatch.context() as patch:
        fixture.install(patch)
        yield fixture


@pytest.fixture
def budget(_mechanical_budget, request):
    _mechanical_budget.active_node = request.node.name
    yield _mechanical_budget
    _mechanical_budget.active_node = None


def _assert_observable(env, obs):
    assert obs.shape == (14,) and obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    assert env.action_space.shape == (2,) and env.action_space.dtype == np.float32
    np.testing.assert_array_equal(env.action_space.low, [-1, -1])
    np.testing.assert_array_equal(env.action_space.high, [1, 1])


def _assert_state_equal(old, new):
    for name, value in vars(old).items():
        np.testing.assert_array_equal(value, getattr(new, name), err_msg=name)


def test_default_parity_and_contract(budget):
    for opponent, sid in (("direct", 940002000), ("dribbling", 940002001),
                          ("adaptive", 940002002)):
        old = budget.reference_env(budget.pitch, opponent=opponent)
        new = budget.env(opponent=opponent)
        controls = random_keeper(3901, sid)
        old_obs, old_info = budget.reset(old, sid)
        new_obs, new_info = budget.reset(new, sid)
        np.testing.assert_array_equal(new_obs, old_obs)
        np.testing.assert_array_equal(new.observation_space.low, old.observation_space.low)
        np.testing.assert_array_equal(new.observation_space.high, old.observation_space.high)
        assert old_info == new_info
        assert asdict(old.scenario) == asdict(new.scenario)
        assert old.steering == new.steering
        _assert_state_equal(old.state, new.state)
        paired_actions = []
        reference_steps = []
        while old.state.outcome == "ongoing":
            action = controls(old_obs)
            reference = budget.step(old, action)
            actual = budget.step(new, action)
            old_obs = reference[0]
            np.testing.assert_array_equal(actual[0], old_obs)
            assert actual[1:] == reference[1:]
            _assert_state_equal(old.state, new.state)
            _assert_observable(new, actual[0])
            paired_actions.append(action)
            reference_steps.append((reference, old.state))
        budget.record("frozen_M3_parity", sid=sid, opponent=opponent,
                      expected="exact reset draws and every state and Gym return",
                      outcome=old.state.outcome, steps=len(reference_steps))
        if opponent == "direct":
            a0 = budget.env("A0")
            obs, info = budget.reset(a0, sid)
            np.testing.assert_array_equal(obs, new_obs)
            assert info == old_info and a0.possession_steering is None
            for action, (expected, expected_state) in zip(paired_actions, reference_steps, strict=True):
                actual = budget.step(a0, action)
                np.testing.assert_array_equal(actual[0], expected[0])
                assert actual[1:] == expected[1:]
                _assert_state_equal(expected_state, a0.state)
            budget.record("A0_direct_identity", sid=sid, outcome=a0.state.outcome,
                          steps=a0.state.steps)


def _rollout(budget, env, obs, keeper):
    frames = []
    while env.state.outcome == "ongoing":
        state = env.state
        steering = env.possession_steering
        action = keeper(obs)
        obs, reward, terminated, truncated, info = budget.step(env, action)
        _assert_observable(env, obs)
        frames.append(dict(
            pre=state, post=env.state, observation=obs, action=action,
            mode=steering.mode, heading=steering.heading, target=steering.target,
            terminated=terminated, truncated=truncated, reward=reward, info=info,
        ))
    return frames


def _synthetic_approach(budget, arm, *, mirror=False):
    env = budget.env(arm)
    budget.reset(env, 940002004)
    steering = env.possession_steering
    # Legal, hand-set states guarantee an eligible bait and a signed keeper response.
    # Use the actual assigned sign on all arms and reflect it for the mirrored fixture.
    if mirror:
        steering.bait_sign *= -1
    scenario = Scenario(9.0, 0.0, 5.0, 20.0, 10.0, 0.0)
    env.scenario = steering.scenario = scenario
    env.state = replace(
        env.state,
        attacker=np.array([9.0, 0.0]), attacker_v=np.array([5.0, 0.0]),
        ball=np.array([9.0, 0.0]), ball_v=np.array([5.0, 0.0]),
        keeper=np.array([17.0, 0.0]), keeper_v=np.array([-1.4, 0.0]),
    )
    return env


def test_seeded_reset_mirror_and_shared_prefix(budget):
    replay_env = budget.env("A4")
    obs, info = budget.reset(replay_env, 940002003)
    original = replay_env.possession_steering
    initial = replay_env.state
    first = _rollout(budget, replay_env, obs, random_keeper(3901, 940002003))
    replay_obs, replay_info = budget.reset(replay_env, 940002003)
    reset = replay_env.possession_steering
    assert reset is not original and reset.bait_sign == original.bait_sign
    assert (reset.mode, reset.heading, reset.bait_step, reset.switch_step) == (
        "approach", 0.0, None, None
    )
    _assert_state_equal(initial, replay_env.state)
    np.testing.assert_array_equal(replay_obs, obs)
    assert replay_info == info
    second = _rollout(budget, replay_env, replay_obs, random_keeper(3901, 940002003))
    assert len(first) == len(second)
    for a, b in zip(first, second, strict=True):
        _assert_state_equal(a["post"], b["post"])
        for key in ("mode", "heading", "target", "info"):
            assert a[key] == b[key]
        np.testing.assert_array_equal(a["action"], b["action"])
    budget.record("seeded_replay", sid=940002003, steps=len(first),
                  random_policy_seed=3901, outcome=replay_env.state.outcome)

    def scripted_episode(arm, mirror=False):
        env = _synthetic_approach(budget, arm, mirror=mirror)
        sign = env.possession_steering.bait_sign
        command = np.array([-1.4, sign * 1.9], dtype=np.float32) / budget.pitch.keeper_speed
        return env, _rollout(budget, env, env._observation(), lambda _: command)

    a1, genuine = scripted_episode("A1")
    a2, timed = scripted_episode("A2")
    a4, reactive = scripted_episode("A4")
    reflected, mirror = scripted_episode("A4", mirror=True)
    assert a1.possession_steering.bait_step == 0
    assert a2.possession_steering.switch_step == 8
    steering = a4.possession_steering
    assert steering.switch_step == reflected.possession_steering.switch_step == 5
    for variant, switch in ((timed, 8), (reactive, 5)):
        for k in range(switch):
            _assert_state_equal(genuine[k]["post"], variant[k]["post"])
            np.testing.assert_array_equal(genuine[k]["observation"], variant[k]["observation"])
        _assert_state_equal(genuine[switch]["pre"], variant[switch]["pre"])
        assert genuine[switch]["heading"] != variant[switch]["heading"]
    reflection = np.array([1, -1])
    assert a4.state.outcome == reflected.state.outcome
    for original_row, mirror_row in zip(reactive, mirror, strict=True):
        for field in ("attacker", "attacker_v", "keeper", "keeper_v", "ball", "ball_v"):
            np.testing.assert_array_equal(
                getattr(original_row["post"], field) * reflection,
                getattr(mirror_row["post"], field),
            )
        assert original_row["heading"] == -mirror_row["heading"]
        assert original_row["post"].time == mirror_row["post"].time
    budget.record("path_prefix_and_reflection", sid=940002004,
                  exact_equal_pre_switch={"A1_A2": 8, "A1_A4": 5},
                  mirrored_steps=len(mirror), mirrored_outcome=a4.state.outcome)
    budget.record(
        "matched_scripted_fixture_outcomes",
        sid=940002004,
        cells=[
            dict(arm=env.possession_steering.arm, outcome=env.state.outcome,
                 steps=len(rows), switch_step=env.possession_steering.switch_step,
                 terminal_time_s=env.state.time)
            for env, rows in ((a1, genuine), (a2, timed), (a4, reactive))
        ],
    )

    first_opposite = next(
        k for k, row in enumerate(reactive)
        if not row["post"].shot and row["heading"] * steering.bait_sign < -1e-12
        and row["post"].time - row["pre"].time > 1e-12
    )
    release = next(k for k, row in enumerate(reactive) if row["post"].shot)
    opposite = reactive[first_opposite]
    switch_state = reactive[steering.switch_step]["pre"]
    budget.record(
        "simulated_reactive_feint", sid=940002004, arm="A4",
        assignment="hand-set legal pre-possession state and fixed keeper velocity request",
        lateral_bait_sign=steering.bait_sign,
        bait_step=steering.bait_step, switch_step=steering.switch_step,
        first_opposite_step=first_opposite, release_step=release,
        bait_time_s=steering.bait_time, switch_time_s=steering.switch_time,
        first_opposite_time_s=opposite["pre"].time,
        first_opposite_lateral_displacement_m=opposite["post"].ball[1] - opposite["pre"].ball[1],
        keeper_lateral_velocity_at_bait_m_s=steering.bait_keeper_v[1],
        keeper_lateral_velocity_at_switch_m_s=switch_state.keeper_v[1],
        release_time_s=reactive[release]["pre"].time,
        terminal_time_s=a4.state.time, outcome=a4.state.outcome,
        target_y_m=a4.state.target_y,
        trace=[
            dict(step=k, time_s=row["pre"].time, end_time_s=row["post"].time,
                 ball_start_m=row["pre"].ball, ball_end_m=row["post"].ball,
                 keeper_start_m=row["pre"].keeper, keeper_end_m=row["post"].keeper,
                 keeper_v_m_s=row["pre"].keeper_v, heading_rad=row["heading"],
                 ball_speed_m_s=np.linalg.norm(row["post"].ball_v),
                 shot=row["post"].shot, mode=row["mode"])
            for k, row in enumerate(reactive)
        ],
    )

    left = _synthetic_approach(budget, "A4")
    right = _synthetic_approach(budget, "A4")
    for env, action in ((left, [0, -1]), (right, [0, 1])):
        budget.step(env, np.array(action, dtype=np.float32))
    assert left.possession_steering.mode == right.possession_steering.mode == "bait"
    assert left.possession_steering.heading == right.possession_steering.heading
    np.testing.assert_array_equal(left.state.ball, right.state.ball)
    np.testing.assert_array_equal(left.state.ball_v, right.state.ball_v)
    assert not np.array_equal(left.state.keeper_v, right.state.keeper_v)
    budget.record("current_keeper_action_isolation", sid=940002004,
                  ball_velocity=left.state.ball_v, left_keeper_velocity=left.state.keeper_v,
                  right_keeper_velocity=right.state.keeper_v)

def _feint_fixture_state(
    env, ball, keeper, *, ball_v=(0.0, 0.0), keeper_v=(0.0, 0.0),
    steps=0, shot=False, target_y=None,
):
    """Set a hand-derived local state after a budgeted fixture reset."""
    point = np.array(ball, dtype=float)
    velocity = np.array(ball_v, dtype=float)
    env.state = State(
        attacker=np.array((16.0, 0.0)) if shot else point.copy(),
        attacker_v=np.zeros(2) if shot else velocity.copy(),
        keeper=np.array(keeper, dtype=float),
        keeper_v=np.array(keeper_v, dtype=float),
        ball=point,
        ball_v=velocity,
        shot=shot,
        time=steps * env.config.dt,
        steps=steps,
        target_y=target_y,
    )
    return env.state


def _motion_fixture_observation(pitch, ball, keeper, ball_v, *, shot=False):
    obs = np.zeros(14, dtype=np.float32)
    position_scales = np.array((pitch.length, pitch.half_width))
    obs[0:2] = obs[8:10] = np.array(ball) / position_scales
    obs[4:6] = np.array(keeper) / position_scales
    obs[10:12] = np.array(ball_v) / max(pitch.dribble_speed[1], pitch.shot_speed[1])
    obs[12] = float(shot)
    return obs


def test_motion_wall_and_partial_segment(budget):
    from football_rl.env import bounded_action, project_motion
    from football_rl.evaluation import positioning_keeper

    pitch = budget.pitch
    h = pitch.dt
    zero = np.zeros(2, dtype=np.float32)
    guarded = budget.env(arm="A4")
    budget.reset(guarded, 940002009)
    v = guarded.scenario.dribble_speed
    depth = guarded.scenario.release_distance
    start_x = pitch.length - depth - 0.8 * v
    before = _feint_fixture_state(
        guarded, (start_x, 10.0), (start_x + pitch.reach + v, 10.0),
        ball_v=(v, 0.0),
    )
    wall_at_start = abs(before.ball[1]) + v * math.sin(0.35) * pitch.dribble_deadline
    assert wall_at_start > 11.9
    _, reward, terminated, truncated, info = budget.step(guarded, zero)
    after = guarded.state
    assert not terminated and not truncated and reward == 0
    assert guarded.possession_steering.mode == "approach"
    assert guarded.possession_steering.bait_step is None
    np.testing.assert_allclose(after.ball, before.ball + h * before.ball_v, atol=1e-12)
    np.testing.assert_array_equal(after.ball_v, before.ball_v)
    budget.record(
        "wall_guard_refuses_otherwise_eligible_bait",
        expected_mode="approach", actual_mode=guarded.possession_steering.mode,
        expected_remaining=0.8, expected_contact_time=1.0,
        actual_wall_projection=float(wall_at_start), wall_limit=11.9,
        outcome=info["outcome"],
    )

    partial = budget.env(arm="A4")
    budget.reset(partial, 940002010)
    partial.scenario = replace(partial.scenario, dribble_speed=6.0, release_distance=10.0)
    partial.possession_steering = partial.possession_steering_factory(
        partial.scenario_id, partial.scenario,
    )
    turn = partial.possession_steering
    theta_before = 0.02
    turn.bait_sign = 1
    turn.mode = "reverse"
    turn.heading = theta_before
    turn.target = -0.35
    turn.cut_sign = -1
    theta_after = theta_before - (8.0 / 6.0) * h
    direction = np.array((math.cos(theta_after), math.sin(theta_after)))
    start = np.array((12.7, 11.65))
    keeper = start + (pitch.reach + 6.0 * h / 2.0) * direction
    before = _feint_fixture_state(
        partial, start, keeper,
        ball_v=(6.0 * math.cos(theta_before), 6.0 * math.sin(theta_before)), steps=98,
    )
    _, reward, terminated, truncated, info = budget.step(partial, zero)
    after = partial.state
    elapsed = after.time - before.time
    delta = after.ball - before.ball
    expected_v = 6.0 * direction
    assert terminated and not truncated and reward == 1
    assert info["outcome"] == "interception" and not after.shot
    assert info["event_fraction"] == pytest.approx(0.5, abs=1e-12)
    assert elapsed == pytest.approx(h / 2.0, abs=1e-12)
    assert turn.heading == pytest.approx(theta_after, abs=1e-12)
    assert -0.35 < turn.heading < -1e-12 and delta[1] < 0.0 and elapsed > 1e-12
    np.testing.assert_allclose(after.ball, start + expected_v * h / 2.0, atol=1e-12)
    np.testing.assert_array_equal(after.attacker, after.ball)
    np.testing.assert_allclose(after.ball_v, expected_v, atol=1e-12)
    np.testing.assert_array_equal(after.attacker_v, after.ball_v)
    assert np.isfinite(after.ball_v).all() and after.ball_v[0] > 0
    assert np.linalg.norm(after.ball_v) == pytest.approx(6.0, abs=1e-12)
    velocity_change = np.linalg.norm(after.ball_v - before.ball_v)
    assert velocity_change <= 8.0 * h + 1e-12
    wall_before = abs(before.ball[1]) + 6.0 * math.sin(0.35) * (5.0 - before.time)
    wall_after = abs(after.ball[1]) + 6.0 * math.sin(0.35) * (5.0 - after.time)
    assert wall_after <= wall_before + 1e-12 and wall_before <= 11.9
    budget.record(
        "fractional_swept_contact_realizes_opposite_motion",
        expected_fraction=0.5, actual_fraction=float(info["event_fraction"]),
        expected_heading=float(theta_after), actual_heading=float(turn.heading),
        expected_elapsed=float(h / 2), actual_elapsed=float(elapsed),
        expected_opposite_displacement=float(-expected_v[1] * h / 2),
        actual_opposite_displacement=float(-delta[1]), velocity_change=float(velocity_change),
        full_tick_speed_change_limit=float(8.0 * h),
        wall_bound_start=float(wall_before), wall_bound_end=float(wall_after),
    )

    overlap = budget.env(arm="A4")
    budget.reset(overlap, 940002011)
    pre = _feint_fixture_state(overlap, (12.7, 0.0), (13.2, 0.0), ball_v=(3.0, 0.0))
    turn = overlap.possession_steering
    turn.mode, turn.heading, turn.target, turn.cut_sign = "reverse", 0.02, -0.35, -1
    _, reward, terminated, truncated, info = budget.step(overlap, zero)
    after = overlap.state
    assert terminated and not truncated and reward == 1
    assert info["event_fraction"] == 0.0 and info["outcome"] == "interception"
    assert after.time == pre.time and after.steps == pre.steps + 1
    assert turn.heading == 0.02 and turn.mode == "reverse"
    np.testing.assert_array_equal(after.ball, pre.ball)
    np.testing.assert_array_equal(after.attacker, pre.attacker)
    np.testing.assert_array_equal(after.keeper, pre.keeper)
    budget.record(
        "existing_overlap_has_zero_opposite_displacement",
        expected_fraction=0.0, actual_fraction=float(info["event_fraction"]),
        expected_heading=0.02, actual_heading=float(turn.heading),
        expected_elapsed=0.0, actual_elapsed=float(after.time - pre.time),
        actual_opposite_displacement=float(after.ball[1] - pre.ball[1]),
    )

    rush = positioning_keeper(pitch, "rush")
    cautious = cautious_pursuit(pitch)
    straight = _motion_fixture_observation(pitch, (9, 0), (17, 0), (3, 0))
    lateral = _motion_fixture_observation(pitch, (17, 7), (17, 0), (3, 0))
    near = _motion_fixture_observation(pitch, (16, 0), (17.5, 0), (3, 0))
    flight = _motion_fixture_observation(pitch, (19, 1), (22, 0), (18, -2), shot=True)
    np.testing.assert_array_equal(cautious(straight), rush(straight))
    np.testing.assert_array_equal(cautious(flight), rush(flight))
    raw_lateral = rush(lateral) * pitch.keeper_speed
    clipped_lateral = cautious(lateral) * pitch.keeper_speed
    side_limit = math.sqrt(16.0 * 0.7)
    assert raw_lateral[1] > side_limit
    assert clipped_lateral[0] == pytest.approx(raw_lateral[0], abs=1e-6)
    assert clipped_lateral[1] == pytest.approx(side_limit, abs=1e-6)
    raw_near = rush(near) * pitch.keeper_speed
    clipped_near = cautious(near) * pitch.keeper_speed
    radial_limit = math.sqrt(16.0 * (1.5 - 0.7))
    assert -raw_near[0] > radial_limit
    np.testing.assert_allclose(clipped_near, (-radial_limit, 0.0), atol=1e-5)
    position = np.array((17.0, 0.0))
    old_velocity = np.zeros(2)
    end, new_velocity = project_motion(
        position, old_velocity, bounded_action(cautious(lateral)), pitch, h,
    )
    assert np.linalg.norm(new_velocity) == pytest.approx(8.0 * h, abs=1e-12)
    np.testing.assert_allclose(end - position, h * new_velocity, atol=1e-12)
    wall_position = np.array((17.0, pitch.half_width))
    wall_end, wall_velocity = project_motion(
        wall_position, np.array((0.0, 1.0)), np.array((0.0, 1.0)), pitch, h,
    )
    np.testing.assert_array_equal(wall_end, wall_position)
    np.testing.assert_array_equal(wall_velocity, np.zeros(2))
    budget.record(
        "cautious_pursuit_caps_and_shared_actuator",
        expected_side_cap=side_limit, actual_side=float(clipped_lateral[1]),
        original_side=float(raw_lateral[1]), original_x=float(raw_lateral[0]),
        actual_x=float(clipped_lateral[0]), expected_radial_cap=radial_limit,
        actual_near_speed=float(np.linalg.norm(clipped_near)),
        original_near_speed=float(np.linalg.norm(raw_near)),
        expected_free_speed_change=float(8.0 * h),
        actual_free_speed_change=float(np.linalg.norm(new_velocity)),
        flight_equal=True, far_straight_equal=True, actual_wall_velocity=wall_velocity.tolist(),
    )


def _assert_fixture_release(budget, env, before):
    zero = np.zeros(2, dtype=np.float32)
    loaded_target = env.scenario.target_y
    clock = before.time
    aim_vector = np.array((budget.pitch.length, loaded_target)) - before.ball
    expected_v = env.scenario.shot_speed * aim_vector / np.linalg.norm(aim_vector)
    _, reward, terminated, truncated, info = budget.step(env, zero)
    state = env.state
    assert not terminated and not truncated and reward == 0
    assert not before.shot and state.shot and info["shot"]
    assert state.target_y == loaded_target
    np.testing.assert_array_equal(state.attacker, before.attacker)
    np.testing.assert_array_equal(state.attacker_v, np.zeros(2))
    np.testing.assert_allclose(state.ball_v, expected_v, atol=1e-12)
    np.testing.assert_allclose(
        state.ball, before.ball + expected_v * (state.time - clock), atol=1e-12,
    )
    return expected_v


def test_release_and_event_order(budget):
    from football_rl.geometry import first_event

    pitch = budget.pitch
    zero = np.zeros(2, dtype=np.float32)
    overlap = budget.env(arm="A4")
    budget.reset(overlap, 940002009)
    ready_x = pitch.length - overlap.scenario.release_distance + 0.02
    before = _feint_fixture_state(
        overlap, (ready_x, 0.0), (ready_x + 0.3, 0.0),
        ball_v=(overlap.scenario.dribble_speed, 0.0),
    )
    _, reward, terminated, truncated, info = budget.step(overlap, zero)
    state = overlap.state
    assert terminated and not truncated and reward == 1
    assert not state.shot and info["outcome"] == "interception"
    assert info["event_fraction"] == 0.0 and state.time == before.time
    assert overlap.possession_steering.mode == "approach"
    np.testing.assert_array_equal(state.ball, before.ball)
    budget.record(
        "existing_contact_preempts_depth_release",
        expected="interception", observed=info["outcome"], expected_fraction=0.0,
        actual_fraction=float(info["event_fraction"]), actual_shot=bool(state.shot),
        expected_reward=1.0, actual_reward=float(reward),
    )

    depth = budget.env(arm="A4", contact_enabled=False)
    budget.reset(depth, 940002010)
    ready_x = pitch.length - depth.scenario.release_distance + 0.02
    heading = 0.10
    steer = depth.possession_steering
    steer.mode = "reverse"
    steer.heading, steer.target = heading, -0.35
    v = depth.scenario.dribble_speed
    before = _feint_fixture_state(
        depth, (ready_x, 1.25), (23.5, 0.0),
        ball_v=(v * math.cos(heading), v * math.sin(heading)), steps=8,
    )
    velocity = _assert_fixture_release(budget, depth, before)
    assert steer.heading == heading
    original_shot_velocity = depth.state.ball_v.copy()
    while True:
        _, reward, terminated, truncated, info = budget.step(depth, zero)
        state = depth.state
        np.testing.assert_array_equal(state.attacker, before.attacker)
        np.testing.assert_array_equal(state.attacker_v, np.zeros(2))
        np.testing.assert_array_equal(state.ball_v, original_shot_velocity)
        assert steer.heading == heading
        if terminated or truncated:
            break
    expected_goal_time = before.time + (pitch.length - before.ball[0]) / velocity[0]
    assert terminated and not truncated and reward == -1 and info["outcome"] == "goal"
    assert state.time == pytest.approx(expected_goal_time, abs=1e-12)
    np.testing.assert_array_equal(state.ball, [pitch.length, depth.scenario.target_y])
    budget.record(
        "mandatory_depth_release_and_uninterrupted_empty_goal_flight",
        release_pre_step=before.steps, release_pre_time=float(before.time),
        expected_velocity=velocity.tolist(), actual_velocity=state.ball_v.tolist(),
        expected_target=float(depth.scenario.target_y), actual_target=float(state.target_y),
        expected_goal_time=float(expected_goal_time), actual_goal_time=float(state.time),
        expected="goal", observed=info["outcome"], expected_reward=-1.0, actual_reward=float(reward),
    )

    deadline = budget.env(arm="A2")
    budget.reset(deadline, 940002011)
    ticks = round(pitch.dribble_deadline / pitch.dt)
    steer = deadline.possession_steering
    steer.mode = "bait"
    steer.bait_step = ticks - 8
    steer.bait_time = (ticks - 8) * pitch.dt
    steer.bait_keeper_v = (0.0, 0.0)
    steer.heading = steer.target = steer.bait_sign * 0.35
    heading = steer.heading
    v = deadline.scenario.dribble_speed
    before = _feint_fixture_state(
        deadline, (12.0, 0.6), (23.5, 0.0),
        ball_v=(v * math.cos(heading), v * math.sin(heading)), steps=ticks,
    )
    assert pitch.length - before.ball[0] > deadline.scenario.release_distance
    assert before.time == pitch.dribble_deadline
    velocity = _assert_fixture_release(budget, deadline, before)
    assert steer.mode == "bait" and steer.switch_step is None and steer.heading == heading
    budget.record(
        "mandatory_deadline_release_preempts_aged_a2_timer",
        expected_release_pre_step=ticks, actual_release_pre_step=deadline.state.steps - 1,
        release_pre_time=float(before.time), expected_switch=None, observed_switch=steer.switch_step,
        expected_velocity=velocity.tolist(), actual_velocity=deadline.state.ball_v.tolist(),
        expected_target=float(deadline.scenario.target_y), actual_target=float(deadline.state.target_y),
    )

    for fixture_id, offset, expected in ((940002009, -0.03, "save"), (940002010, 0.0, "goal")):
        racing = budget.env(arm="A4")
        budget.reset(racing, fixture_id)
        keeper_y = math.sqrt(pitch.reach**2 - 0.5**2) + offset
        before = _feint_fixture_state(
            racing, (24.8, -0.6), (24.5, keeper_y),
            ball_v=(5, 15), shot=True, target_y=0.0,
        )
        relative = before.ball - before.keeper
        delta = pitch.dt * before.ball_v
        a = float(delta @ delta)
        b = float(relative @ delta)
        c = float(relative @ relative - pitch.reach**2)
        contact_fraction_expected = (-b - math.sqrt(b * b - a * c)) / a
        goal_fraction_expected = (pitch.length - before.ball[0]) / delta[0]
        if expected == "save":
            assert contact_fraction_expected < goal_fraction_expected
            expected_fraction = contact_fraction_expected
            expected_reward = 1.0
        else:
            assert contact_fraction_expected == pytest.approx(goal_fraction_expected, abs=1e-12)
            expected_fraction = goal_fraction_expected
            expected_reward = -1.0
        _, reward, terminated, truncated, info = budget.step(racing, zero)
        assert terminated and not truncated and reward == expected_reward
        assert info["outcome"] == expected
        assert info["event_fraction"] == pytest.approx(expected_fraction, abs=1e-12)
        assert info["time"] == pytest.approx(expected_fraction * pitch.dt, abs=1e-12)
        if expected == "save":
            assert racing.state.ball[0] < pitch.length
        else:
            np.testing.assert_array_equal(racing.state.ball, [pitch.length, 0.0])
        budget.record(
            "swept_save_before_goal" if expected == "save" else "legal_goal_wins_contact_tie",
            expected_contact_fraction=contact_fraction_expected, expected_goal_fraction=goal_fraction_expected,
            expected_event_fraction=expected_fraction, actual_event_fraction=float(info["event_fraction"]),
            expected=expected, observed=info["outcome"],
            expected_reward=expected_reward, actual_reward=float(reward),
        )

    assert first_event(0.8, (0.8, "miss", np.array((25.0, 3.66))), True) == (0.8, "save")
    budget.record(
        "closed_reach_wins_illegal_exit_tie",
        expected="save", observed="save", event_fraction=0.8, pure_geometry=True,
    )

    horizon = budget.env(arm="A4")
    budget.reset(horizon, 940002011)
    before = _feint_fixture_state(
        horizon, (20.0, 0.0), (23.5, 3.0), ball_v=(15.0, 0.0),
        steps=round(pitch.horizon / pitch.dt) - 1, shot=True, target_y=0.0,
    )
    _, reward, terminated, truncated, info = budget.step(horizon, zero)
    after = horizon.state
    assert not terminated and truncated and horizon.state.shot
    assert reward == 0 and info["outcome"] == "truncated"
    assert after.time == pitch.horizon and after.steps == before.steps + 1
    expected_ball = before.ball + before.ball_v * (pitch.horizon - before.time)
    np.testing.assert_allclose(horizon.state.ball, expected_ball, atol=1e-12)
    budget.record(
        "horizon_truncates_without_terminal_reward",
        expected="truncated", observed=info["outcome"],
        expected_time=pitch.horizon, actual_time=float(after.time),
        expected_reward=0.0, actual_reward=float(reward),
        terminated=bool(terminated), truncated=bool(truncated),
    )


def test_bait_and_reversal_clock(budget):
    scenario = Scenario(8, 0, 5, 20, 8, 0)
    pitch, config = budget.pitch, budget.config

    def rule(arm):
        return FeintSteering(arm, 940002005, scenario, pitch, config)

    def take(steer, k, *, y_speed=0, kx=16, vx=-1, time=None, x=8, bvx=5):
        t = k * pitch.dt if time is None else time
        return steer.velocity(
            (x, 0.0), (bvx, 0.0), (kx, 0.0), (vx, steer.bait_sign * y_speed),
            k, t, pitch.dt,
        )

    genuine = rule("A1")
    take(genuine, 0)
    sign = genuine.bait_sign
    assert genuine.bait_step == 0 and genuine.target == sign * 0.35
    take(genuine, 1, kx=8)
    assert genuine.mode == "bait" and genuine.target == sign * 0.35

    timed = rule("A2")
    take(timed, 0)
    for k in range(1, 8):
        take(timed, k, kx=7, vx=0)
        assert timed.switch_step is None
    take(timed, 8, kx=7, vx=0)
    assert timed.switch_step == 8 and timed.switch_time == pytest.approx(0.4)
    assert timed.cut_sign == -sign and timed.target == -sign * 0.35
    take(timed, 9)
    assert timed.switch_step == 8 and timed.target == -sign * 0.35

    bounds = [
        ("equal", 0.315, 0.0, 1.5, -1.0, True),
        ("below_heading", 0.315 - 1e-6, 0.0, 2.0, -1.0, False),
        ("below_lateral", 0.315, 0.0, 1.5 - 1e-6, -1.0, False),
        ("equal_increment", 0.315, 1.0, 1.8, -1.0, True),
        ("below_increment", 0.315, 1.0, 1.8 - 1e-6, -1.0, False),
        ("below_inward", 0.315, 0.0, 2.0, -1.0 + 1e-6, False),
    ]
    for label, heading, start_y, current_y, vx, expected in bounds:
        reactive = rule("A4")
        take(reactive, 0, y_speed=start_y)
        reactive.heading = sign * heading
        take(reactive, 11, y_speed=current_y, vx=vx)
        assert (reactive.switch_step == 11) == expected, label
        if expected:
            assert reactive.target == -sign * 0.35
        budget.record("reactive_commitment_boundary", boundary=label, expected_switch=expected,
                      observed_switch=reactive.switch_step is not None)

    for arm, expected_step in (("A1", None), ("A3", 1), ("A4", None)):
        steer = rule(arm)
        take(steer, 0, y_speed=1.49)
        take(steer, 1, y_speed=1.5)
        assert steer.switch_step == expected_step
        if arm == "A3":
            assert steer.bait_step is None and steer.cut_sign == -sign
            take(steer, 2, y_speed=-2.0, kx=8)
            assert steer.switch_step == 1 and steer.target == -sign * 0.35

    for arm in ("A1", "A2", "A3", "A4"):
        steer = rule(arm)
        take(steer, 0, kx=8)
        take(steer, 8, y_speed=2)
        assert steer.mode == "continue" and steer.target == 0
        assert steer.bait_step is None and steer.switch_step is None

    for k, keeper_x, expected in ((11, 16, True), (12, 16, False), (11, 8, False)):
        reactive = rule("A4")
        take(reactive, 0)
        reactive.heading = sign * 0.35
        take(reactive, k, y_speed=2, kx=keeper_x)
        assert (reactive.switch_step == k) == expected
        if not expected:
            assert reactive.mode == "continue" and reactive.target == sign * 0.35
            take(reactive, k + 1, y_speed=2)
            assert reactive.mode == "continue" and reactive.switch_step is None
        budget.record("reactive_window_or_pass", age=k, keeper_x=keeper_x,
                      expected_switch=expected, observed_switch=reactive.switch_step is not None,
                      reason=reactive.lock_reason)

    for arm, time, expected in (("A1", 4.3499, True), ("A1", 4.3501, False),
                                ("A3", 4.7001, False), ("A3", 4.6999, True)):
        steer = rule(arm)
        take(steer, 0, time=time, y_speed=2)
        assert (steer.mode != "approach") == expected
        budget.record("remaining_time_gate", arm=arm, time_s=time,
                      expected_activation=expected, observed_mode=steer.mode)
    for label, query, expected in (
        ("distance_equal", dict(kx=19), True),
        ("distance_over", dict(kx=19.0001), False),
        ("closing_equal", dict(x=12, kx=14.5, vx=0, bvx=1), True),
        ("closing_below", dict(x=12, kx=14.5, vx=0, bvx=0.9999), False),
        ("contact_time_below", dict(x=10, kx=13.2999, vx=-1, bvx=3), False),
        ("contact_time_above_min", dict(x=10, kx=13.3001, vx=-1, bvx=3), True),
        ("contact_time_below_max", dict(x=10, kx=14.6999, vx=-1, bvx=1), True),
        ("contact_time_above", dict(x=10, kx=14.7001, vx=-1, bvx=1), False),
    ):
        steer = rule("A1")
        take(steer, 0, **query)
        assert (steer.mode == "bait") == expected, label
        budget.record("bait_geometry_gate", boundary=label,
                      expected_activation=expected, observed_mode=steer.mode)
    budget.record("timing_and_locked_targets", timed_age=timed.switch_step,
                  genuine_target=genuine.target, unbaited_cut_step=1,
                  before_onset_passes_locked=4)
