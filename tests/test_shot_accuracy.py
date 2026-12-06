"""Hand-authored geometry and synthetic IDs only. Never open a scientific bank."""

from dataclasses import fields, replace
from math import atan2, degrees, hypot, radians, sin, cos, tan
from pathlib import Path
from statistics import NormalDist
import subprocess
import sys
from types import ModuleType

import numpy as np
import pytest

from football_rl import FootballEnv, PitchConfig
from football_rl import shot_accuracy_env as research
from football_rl.shot_accuracy import (
    SCALES_DEG,
    SHOT_TAG,
    noisy_target,
    standardized_draw,
)
from football_rl.shot_accuracy_env import ShotAccuracyEnv


FIX = 1_890_000_000
BASE = "27527610ce9f31cf62d5ba95ccd2f526e74a1114"
ROOT = Path(__file__).resolve().parents[1]


def fixture_env(
    sigma=4,
    *,
    ball=(15.0, 0.0),
    keeper=(23.5, -8.0),
    aim=3.4,
    speed=18.5,
    contact=True,
    opponent="direct",
    config=None,
):
    env = ShotAccuracyEnv(
        config, opponent=opponent, contact_enabled=contact, sigma_degrees=sigma
    )
    env.reset(options={"scenario_id": FIX})
    p = np.array(ball)
    env.state = replace(
        env.state, ball=p.copy(), attacker=p.copy(), keeper=np.array(keeper)
    )
    env.scenario = replace(
        env.scenario, release_distance=12.0, target_y=aim, shot_speed=speed
    )
    return env


def finish(env):
    for _ in range(160):
        obs, reward, terminal, truncated, info = env.step([0, 0])
        assert env.observation_space.contains(obs)
        if terminal or truncated:
            assert terminal != truncated
            assert reward == info["base_reward"]
            return env.terminal_record(info)
    pytest.fail("Fixture exceeded horizon")


def assert_state_bytes(actual, expected):
    for f in fields(expected):
        a, b = getattr(actual, f.name), getattr(expected, f.name)
        if isinstance(b, np.ndarray):
            assert (
                a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
            )
        else:
            assert a == b


@pytest.fixture(scope="module")
def pinned_env():
    # Read the independent simulator from its pinned Git object, in memory only.
    def frozen(name):
        return subprocess.check_output(
            ["git", "show", f"{BASE}:src/football_rl/{name}.py"], cwd=ROOT
        )

    for name in ("config", "opponents", "geometry", "evaluation"):
        assert (ROOT / f"src/football_rl/{name}.py").read_bytes() == frozen(name)
    module = ModuleType("football_rl._pinned_shot_test")
    module.__package__ = "football_rl"
    sys.modules[module.__name__] = module
    try:
        exec(compile(frozen("env"), f"{BASE}:env.py", "exec"), module.__dict__)
        yield module.FootballEnv
    finally:
        del sys.modules[module.__name__]


@pytest.mark.parametrize("opponent", ["direct", "dribbling", "adaptive"])
def test_disabled_and_zero_match_independent_frozen_simulator(
    pinned_env, opponent, monkeypatch
):
    def forbidden(*args):
        pytest.fail("Zero noise invoked the angular or random implementation")

    monkeypatch.setattr(research, "noisy_target", forbidden)
    monkeypatch.setattr(research, "standardized_draw", forbidden)
    baseline = pinned_env(opponent=opponent)
    variants = [
        FootballEnv(opponent=opponent),
        ShotAccuracyEnv(opponent=opponent, sigma_degrees=0),
    ]
    for sid in (FIX, FIX + 1):
        kwargs = dict(seed=123, options={"scenario_id": sid})
        obs, info = baseline.reset(**kwargs)
        for env in variants:
            ob, log = env.reset(**kwargs)
            assert log == info and ob.tobytes() == obs.tobytes()
            assert_state_bytes(env.state, baseline.state)
        while baseline.state.outcome == "ongoing":
            action = np.array([-0.3, sin(baseline.state.steps)], dtype=np.float32)
            obs, *rest = baseline.step(action)
            for env in variants:
                ob, *observed = env.step(action)
                assert ob.tobytes() == obs.tobytes() and rest == observed
                assert_state_bytes(env.state, baseline.state)
        assert variants[1].release and variants[1].release.z is None


@pytest.mark.parametrize("opponent", ["direct", "dribbling", "adaptive"])
def test_common_draw_prefix_release_timing_and_reset(opponent, monkeypatch):
    calls = []

    def traced_draw(sid):
        calls.append(sid)
        return standardized_draw(sid)

    monkeypatch.setattr(research, "standardized_draw", traced_draw)
    envs = [
        ShotAccuracyEnv(sigma_degrees=d, opponent=opponent, contact_enabled=False)
        for d in SCALES_DEG
    ]
    records = []
    for sid in (FIX + 2, FIX + 3, FIX + 2):
        obs = [e.reset(seed=13, options={"scenario_id": sid})[0] for e in envs]
        assert all(e.release is None for e in envs)
        assert all(
            e.scenario == envs[0].scenario and e.steering == envs[0].steering
            for e in envs
        )
        calls.clear()
        while not envs[0].state.shot:
            for e, o in zip(envs, obs):
                assert o.tobytes() == obs[
                    0
                ].tobytes() and e.observation_space.shape == (14,)
                assert_state_bytes(e.state, envs[0].state)
            assert not calls
            # Each action uses only its own incoming 14-vector, including on the release step.
            actions = [np.array([-0.15, o[9] - o[5]], dtype=np.float32) for o in obs]
            assert all(a.tobytes() == actions[0].tobytes() for a in actions)
            obs = [e.step(a)[0] for e, a in zip(envs, actions)]
        assert calls == [sid] * 3
        z = envs[1].release.z
        for e, o in zip(envs, obs):
            r = e.release
            assert (r.steps, r.time, r.origin, r.intended_y) == (
                envs[0].release.steps,
                envs[0].release.time,
                envs[0].release.origin,
                envs[0].release.intended_y,
            )
            assert np.array_equal(e.state.keeper, envs[0].state.keeper)
            assert o[12] == 1 and "release" not in e._info() and "z" not in e._info()
            if e.sigma_degrees:
                assert r.z == z
                theta = atan2(r.intended_y - r.origin[1], e.config.length - r.origin[0])
                assert degrees(atan2(*e.state.ball_v[::-1]) - theta) == pytest.approx(
                    e.sigma_degrees * z
                )
                assert not np.array_equal(o[10:12], obs[0][10:12])
            assert (
                e.np_random.bit_generator.state == envs[0].np_random.bit_generator.state
            )
        for e in envs:
            finish(e)
        assert calls == [sid] * 3
        records.append(
            [
                (e.release, e.state.outcome, e.state.time, tuple(e.state.ball))
                for e in envs
            ]
        )
    assert records[0] == records[2] and records[0] != records[1]


def test_one_uniform_conditional_distribution_and_forward_support():
    normal = NormalDist()
    a, b = normal.cdf(-3), normal.cdf(3)
    # Synthetic PRNG unit check only. No resets, shots, policies or sample selection.
    ids = range(FIX, FIX + 4096)
    z = np.array([standardized_draw(i) for i in ids])
    u = np.array(
        [np.random.Generator(np.random.PCG64([i, SHOT_TAG])).random() for i in ids]
    )
    np.testing.assert_allclose(
        [(normal.cdf(v) - a) / (b - a) for v in z], u, atol=5e-16, rtol=0
    )
    assert np.max(abs(z)) < 3 and z.min() < -2.5 and z.max() > 2.5
    assert (
        abs(z.mean()) < 0.05 and abs(z.var() - (1 - 6 * normal.pdf(3) / (b - a))) < 0.06
    )
    c = PitchConfig()
    depth = c.release_distance[0] - c.dt * c.dribble_speed[1]
    max_angle = atan2(c.half_width + c.target_y_limit, depth) + radians(3 * 8)
    assert degrees(max_angle) < 88
    for sign in (-1, 1):
        origin = np.array([c.length - depth, -sign * c.half_width])
        y = noisy_target(origin, c.length, sign * c.target_y_limit, 8, sign * 3)
        vx = c.shot_speed[0] * depth / hypot(depth, y - origin[1])
        assert vx == pytest.approx(c.shot_speed[0] * cos(max_angle)) and vx > 0


@pytest.mark.parametrize(
    "z,keeper,expected,fixed",
    [
        (-1.0, (23.5, -8.0), "goal", "goal"),
        (1.5, (23.5, -8.0), "natural_miss", "miss"),
        (-1.0, (20.0, 1.3), "on_target_save", "goal"),
        (1.5, (20.0, 2.3), "off_target_contact", "miss"),
    ],
)
def test_contact_classification_and_shot_fixed_replay(
    z, keeper, expected, fixed, monkeypatch
):
    monkeypatch.setattr(research, "standardized_draw", lambda _: z)
    e = fixture_env(keeper=keeper)
    reference = fixture_env(keeper=keeper, contact=False)
    r, no_contact = finish(e), finish(reference)
    assert r["detail"] == expected and r["shot_fixed"] == no_contact["shot_fixed"]
    assert r["shot_fixed"] == dict(
        outcome=fixed,
        time=no_contact["time"],
        point=(no_contact["ball_x"], no_contact["ball_y"]),
    )
    assert r["release"]["intended_y"] == 3.4
    y = 10 * tan(atan2(3.4, 10) + radians(4) * z)
    assert r["release"]["realized_y"] == pytest.approx(y)
    assert r["base_reward"] == (-1 if expected == "goal" else 1)
    assert 0 < r["event_fraction"] < 1
    if expected.endswith(("save", "contact")):
        assert r["outcome"] == "save" and r["time"] < no_contact["time"]


@pytest.mark.parametrize("sigma", SCALES_DEG)
@pytest.mark.parametrize("overlap", [True, False])
def test_identical_interceptions_never_draw(sigma, overlap, monkeypatch):
    monkeypatch.setattr(
        research, "standardized_draw", lambda _: pytest.fail("Drew before release")
    )
    e = fixture_env(sigma, ball=(13.0, 0.0), keeper=(13.0 if overlap else 13.75, 0.0))
    if not overlap:
        e.scenario = replace(e.scenario, release_distance=8.0)
    r = finish(e)
    assert r["detail"] == "pre_release_interception" and r["base_reward"] == 1
    assert not r["shot"] and r["release"] is r["shot_fixed"] is r["on_target"] is None
    assert r["event_fraction"] == pytest.approx(
        0 if overlap else 0.05 / (e.scenario.dribble_speed * 0.05)
    )


def test_mirrored_straight_flights_and_fractional_sideline(monkeypatch):
    monkeypatch.setattr(research, "standardized_draw", lambda _: -3.0)
    left = fixture_env(8, ball=(17.0, 10.0), aim=-3.4, contact=False)
    mirror = np.array([1, -1])
    right = fixture_env(
        8, ball=(17.0, -10.0), keeper=(23.5, 8.0), aim=3.4, contact=False
    )
    while left.state.outcome == "ongoing":
        start = left.state
        monkeypatch.setattr(research, "standardized_draw", lambda _: -3.0)
        _, *flags, info = left.step([-0.2, 0.3])
        monkeypatch.setattr(research, "standardized_draw", lambda _: 3.0)
        _, *other_flags, other = right.step([-0.2, -0.3])
        s = left.state
        assert flags == other_flags and info["outcome"] == other["outcome"]
        np.testing.assert_allclose(s.ball, right.state.ball * mirror)
        np.testing.assert_allclose(s.ball_v, right.state.ball_v * mirror)
        np.testing.assert_allclose(s.keeper, right.state.keeper * mirror)
        if start.shot:
            assert np.array_equal(s.ball_v, start.ball_v)
        assert s.ball_v[0] > 0 and np.linalg.norm(s.ball_v) == pytest.approx(
            left.scenario.shot_speed
        )
        np.testing.assert_allclose(
            s.ball - start.ball, (s.time - start.time) * s.ball_v, atol=1e-13
        )
    r = left.terminal_record(info)
    assert r["detail"] == "natural_miss" and r["ball_y"] == -12 and r["ball_x"] < 25
    assert r["release"]["realized_y"] < -12 and 0 < r["event_fraction"] < 1
    assert r["shot_fixed"]["point"] == (r["ball_x"], r["ball_y"])


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("side,outcome", [(-1, "goal"), (0, "miss"), (1, "miss")])
def test_realized_post_to_one_ulp(sign, side, outcome, monkeypatch):
    p = PitchConfig().goal_half_width
    endpoint = sign * (np.nextafter(p, -np.inf if side < 0 else np.inf) if side else p)
    # Isolate the crossing contract from representability of a particular angle.
    monkeypatch.setattr(research, "noisy_target", lambda *args: endpoint)
    r = finish(fixture_env(contact=False, aim=0.0))
    assert r["outcome"] == outcome and r["ball_y"] == endpoint
    assert r["on_target"] == (side < 0) and r["shot_fixed"]["outcome"] == outcome


@pytest.mark.parametrize("endpoint", [0.0, 3.66])
@pytest.mark.parametrize("offset", [-0.03, 0.0, 0.03])
def test_ordered_crossing_contact_and_ties(endpoint, offset, monkeypatch):
    monkeypatch.setattr(research, "noisy_target", lambda *args: endpoint)
    e = fixture_env(
        ball=(24.8, endpoint - 0.6),
        keeper=(24.5, endpoint + (0.7**2 - 0.5**2) ** 0.5 + offset),
        aim=1.0,
        speed=hypot(5, 15),
    )
    r = finish(e)
    if offset < 0 or (offset == 0 and endpoint != 0):
        assert r["detail"] == (
            "on_target_save" if endpoint == 0 else "off_target_contact"
        )
        assert r["event_fraction"] <= 0.8 + 1e-12
    else:
        assert r["detail"] == ("goal" if endpoint == 0 else "natural_miss")
        assert r["time"] == pytest.approx(0.04) and r[
            "event_fraction"
        ] == pytest.approx(0.8)


@pytest.mark.parametrize("horizon,expected", [(0.02, "truncated"), (0.025, "goal")])
def test_partial_horizon_and_exact_horizon_crossing(horizon, expected, monkeypatch):
    monkeypatch.setattr(research, "standardized_draw", lambda _: 0.0)
    r = finish(
        fixture_env(
            config=PitchConfig(horizon=horizon), ball=(24.5, 0.0), aim=0.0, speed=20.0
        )
    )
    assert r["outcome"] == r["shot_fixed"]["outcome"] == expected
    assert r["time"] == r["shot_fixed"]["time"] == horizon
    assert r["base_reward"] == (0 if expected == "truncated" else -1)


def test_adaptive_stationary_ghost_can_change_aim():
    actual = finish(fixture_env(opponent="adaptive", keeper=(22.0, 3.0)))
    ghost = finish(fixture_env(opponent="adaptive", keeper=(23.5, 0.0), contact=False))
    assert ghost["release"]["z"] == actual["release"]["z"]
    assert ghost["release"]["intended_y"] == -actual["release"]["intended_y"] == 3.4
    assert ghost["shot_fixed"]["point"] != actual["shot_fixed"]["point"]


@pytest.mark.parametrize(
    "dx,detail",
    [
        (-0.03, "off_target_contact"),
        (0.0, "off_target_contact"),
        (0.03, "natural_miss"),
    ],
)
def test_sideline_contact_before_at_and_after_crossing(dx, detail, monkeypatch):
    # Prescribe the ray to isolate a sideline tie at (22, 12), u = 0.8.
    monkeypatch.setattr(research, "noisy_target", lambda *args: 15.0)
    r = finish(
        fixture_env(
            ball=(21.8, 11.8), keeper=(22.7 + dx, 12.0), aim=0.0, speed=hypot(5, 5)
        )
    )
    assert r["detail"] == detail and r["shot_fixed"]["outcome"] == "miss"
    np.testing.assert_allclose(r["shot_fixed"]["point"], (22.0, 12.0))
    if dx == 0:
        assert r["event_fraction"] == pytest.approx(0.8)
