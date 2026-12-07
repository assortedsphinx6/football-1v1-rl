"""Final factory conformance. Every reset uses a manufactured physical scenario."""

from dataclasses import asdict, replace
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import gymnasium as gym
import numpy as np
import pytest

from football_rl.env import FootballEnv, Scenario
from football_rl.research import final_env as adapter
from football_rl.research.final_contract import Episode, training_assignments
from football_rl.research.protocol import canonical, digest

NATIVE = "7b9f01436d455f8b40e245c001a6b55d31a02447"
ROOT = Path(__file__).resolve().parents[1]
SHOT_DOMAIN = sha256(b"manufactured shot").hexdigest()
POLICY_DOMAIN = sha256(b"manufactured policy").hexdigest()
ZERO = np.zeros(2, dtype=np.float32)


def episode(opponent="fixed_actual", sid=37, occurrence=0):
    version = "v1" if opponent in ("direct", "dribbling", "adaptive") else "v2"
    return Episode(version, opponent, sid, occurrence, SHOT_DOMAIN, POLICY_DOMAIN)


@pytest.fixture(autouse=True)
def manufactured(monkeypatch):
    # No assigned scientific start is generated, even by the native reference.
    monkeypatch.setattr(
        Scenario,
        "from_id",
        classmethod(lambda cls, sid, c: cls(10.0, 0.5, 5.0, 20.0, 8.0, -0.75)),
    )


def start(opponent="fixed_actual", **kwargs):
    assignment = episode(opponent, **kwargs)
    env = adapter.make_env(assignment.version, assignment=lambda: assignment)
    env.reset()
    return env


def pose(
    env,
    *,
    depth=13.0,
    y=0.0,
    gap=(3.0, 0.0),
    ball_v=(5.0, 0.0),
    keeper_v=(0.0, 0.0),
    steps=0,
):
    native = env.unwrapped
    ball = np.array([native.config.length - depth, y])
    velocity = np.array(ball_v, dtype=float)
    native.state = replace(
        native.state,
        attacker=ball.copy(),
        ball=ball,
        attacker_v=velocity.copy(),
        ball_v=velocity,
        keeper=ball + gap,
        keeper_v=np.array(keeper_v, dtype=float),
        steps=steps,
        time=steps * native.config.dt,
    )


def trajectory(actual, native):
    # Physical states use float64. A comparison of the rounded public vectors alone
    # could conceal divergent geometry or terminal event times.
    for i in range(160):
        command = np.array([-0.2, 0.4 if i % 4 else -0.8], np.float32)
        a, reward, term, trunc, info = actual.step(command)
        b, r, t, u, ref = native.step(command)
        np.testing.assert_array_equal(a, b)
        for k, v in asdict(native.state).items():
            np.testing.assert_array_equal(getattr(actual.unwrapped.state, k), v)
        assert (reward, term, trunc) == (r, t, u)
        assert {k: info[k] for k in ref} == ref
        if term or trunc:
            return info["final_terminal"], ref
    pytest.fail("No native terminal transition")


@pytest.mark.parametrize(
    "opponent,sid", [("direct", 37), ("dribbling", 38), ("adaptive", 37)]
)
def test_v1_native_trajectory_and_assigned_stratum(opponent, sid, monkeypatch):
    def unexpected(*args):
        pytest.fail("Unregistered shot RNG or forecast")

    monkeypatch.setattr(adapter._BalancedRelease, "_shot_uniform", unexpected)
    monkeypatch.setattr(adapter, "forecast", unexpected)
    ep = episode(opponent, sid)
    env = adapter.make_env("v1", assignment=lambda: ep)
    native = FootballEnv(opponent=opponent)
    options = {"scenario_id": sid}
    obs, info = env.reset(seed=91, options=options)
    expected, ref = native.reset(seed=91, options=options)
    assert type(env.unwrapped) is FootballEnv
    assert (
        env.observation_space == native.observation_space
        and env.action_space == native.action_space
    )
    np.testing.assert_array_equal(obs, expected)
    assert {k: info[k] for k in ref} == ref
    assert info["opponent_id"] == opponent
    assert asdict(env.unwrapped.scenario) == info["final_reset"]["scenario"]
    assert info["final_reset"]["steering"] == (
        asdict(native.steering) if native.steering else None
    )
    assert env.unwrapped.steering == native.steering
    term, _ = trajectory(env, native)
    assert term["raw_prefix"]["shot_draws"] == 0 and term["release"]["z"] is None


@pytest.fixture(scope="module")
def native_driver(tmp_path_factory):
    """Import the accepted native oracle from its exact Git objects, never at runtime."""
    dest = tmp_path_factory.mktemp("native-r3")
    package = "football_rl.research"
    contents = {}
    for name in ("strategic_forecast", "strategic"):
        ref = f"{NATIVE}:src/football_rl/research/{name}.py"
        res = subprocess.run(["git", "show", ref], cwd=ROOT, capture_output=True)
        if res.returncode:
            pytest.skip(f"Fetch accepted R3 source {NATIVE} for live native parity")
        contents[name] = res.stdout
    with pytest.MonkeyPatch.context() as m:
        for name, source in contents.items():
            path = dest / f"{name}.py"
            path.write_bytes(source)
            fullname = f"{package}.{name}"
            spec = importlib.util.spec_from_file_location(fullname, path)
            module = importlib.util.module_from_spec(spec)
            m.setitem(sys.modules, fullname, module)
            spec.loader.exec_module(module)
        yield module


@pytest.mark.parametrize(
    "opponent,aim,timing",
    [
        ("fixed_actual", "actual", "fixed"),
        ("pressure_actual", "actual", "reactive"),
        ("fixed_risk", "risk", "fixed"),
    ],
)
def test_v2_live_native_driver(native_driver, opponent, aim, timing, monkeypatch):
    sid, tag, draw = 37, 758, 3
    # Equal innovations, leaving the native reference draw and transform intact.
    uniform = np.random.default_rng([sid, tag + draw]).random()
    calls = []
    monkeypatch.setattr(
        adapter._BalancedRelease,
        "_shot_uniform",
        lambda native: calls.append(native.shot_key) or uniform,
    )
    env = start(opponent, sid=sid)
    native = native_driver.StrategicEnv(
        native_driver.Strategy(aim=aim, timing=timing, noise=4),
        range(sid, sid + 1),
        draw,
        tag,
    )
    obs, _ = native.reset(seed=sid, options={"scenario_id": sid})
    np.testing.assert_array_equal(obs, env.unwrapped._observation())
    for e in (env, native):
        pose(e, depth=13.0, y=0.25, gap=(2.8, 0.6), keeper_v=(-1.0, 0.4))
    # Fixed and held-out see a moving but laterally distant keeper until mandatory.
    if timing == "fixed":
        for e in (env, native):
            pose(e, depth=8.5, gap=(8.0, 2.0), keeper_v=(1.0, -1.0))
    row, info = trajectory(env, native)
    expected = native.terminal_record(info)
    assert calls == [episode(opponent, sid).key("episode_shot")]
    assert row["detail"] == expected["detail"]
    assert row["release"]["reason"] == expected["release_reason"]
    assert row["release"]["trigger_ttc"] == expected["trigger_ttc"]
    for k, v in expected["release"].items():
        np.testing.assert_array_equal(row["release"][k], v)
    assert canonical(row["shot_fixed"]) == canonical(expected["shot_fixed"])


@pytest.mark.parametrize(
    "depth,gap,keeper_v,steps,event",
    [
        (8.0, (0.7, 0.0), (0.0, 0.0), 0, "interception"),
        (8.0, (2.0, 0.0), (0.0, 0.0), 0, "mandatory"),
        (14.0, (3.2, 0.0), (0.0, 0.0), 0, "pressure"),  # 0.7 m disc at precisely 0.5 s
        (14.000001, (2.0, 0.0), (0.0, 0.0), 0, None),
        (14.0, (3.20001, 0.0), (0.0, 0.0), 0, None),
        (13.0, (2.0, 0.70001), (0.0, 0.0), 0, None),
        (13.0, (2.0, 0.0), (5.0, 0.0), 0, None),
        (13.0, (2.0, 0.0), (6.0, 0.0), 0, None),
        (
            13.0,
            (2.0, 0.0),
            (0.0, 0.0),
            100,
            "mandatory",
        ),  # dribble deadline overrides pressure
    ],
)
def test_incoming_geometry_priority_and_action_isolation(
    depth, gap, keeper_v, steps, event, monkeypatch
):
    seen = []
    original = adapter.pressure_ttc

    def pressure(*args):
        seen.append("pressure")
        return original(*args)

    monkeypatch.setattr(adapter, "pressure_ttc", pressure)
    monkeypatch.setattr(
        adapter._BalancedRelease,
        "_shot_uniform",
        lambda key: seen.append("draw") or 0.73,
    )
    records = []
    for command in ([-1, 1], [1, -1]):
        env = start("pressure_actual")
        pose(env, depth=depth, gap=gap, keeper_v=keeper_v, steps=steps)
        seen.clear()
        _, reward, term, trunc, info = env.step(command)
        if event == "interception":
            assert (reward, term, trunc) == (1.0, True, False) and seen == []
            assert info["final_terminal"]["raw_prefix"]["shot_draws"] == 0
        elif event is None:
            assert not info["shot"] and seen == ["pressure"]
        else:
            assert info["release"]["reason"] == event
            assert seen == (["pressure", "draw"] if event == "pressure" else ["draw"])
            records.append(info["release"])
    if records:
        assert records[0] == records[1]


@pytest.mark.parametrize("opponent", ["fixed_actual", "pressure_actual", "fixed_risk"])
def test_target_tie_forecast_cost_and_future_noise_isolation(opponent, monkeypatch):
    original = adapter.forecast

    def forecast(*a, **kw):
        order.append("forecast")
        return original(*a, **kw)

    monkeypatch.setattr(adapter, "forecast", forecast)
    for tie in (-1.0, 1.0):
        releases = []
        for u in (0.015, 0.985):
            order = []
            env = start(opponent)
            env.unwrapped.scenario = replace(env.unwrapped.scenario, target_y=tie)
            pose(env, depth=8.0, gap=(6.5, 0.0))
            choose = env.unwrapped._choose

            def mark(s):
                order.append("choose")
                return choose(s)

            monkeypatch.setattr(env.unwrapped, "_choose", mark)
            monkeypatch.setattr(
                adapter._BalancedRelease,
                "_shot_uniform",
                lambda key: order.append("noise") or u,
            )
            *_, info = env.step(ZERO)
            assert order == (
                ["choose", "forecast", "noise"]
                if opponent == "fixed_risk"
                else ["choose", "noise"]
            )
            releases.append(info["release"])
        assert releases[0]["realized_y"] != releases[1]["realized_y"]
        assert releases[0]["intended_y"] == releases[1]["intended_y"]
        grid = np.linspace(-3.4, 3.4, 5)
        index = 1 if opponent == "fixed_risk" else 0
        assert releases[0]["intended_y"] == grid[index if tie < 0 else -1 - index]


def test_rng_occurrence_and_paired_assessment():
    episodes = list(
        training_assignments(
            "v2",
            [(37, "fixed_actual")] * 9,
            shot_domain=SHOT_DOMAIN,
            policy_domain=POLICY_DOMAIN,
        )
    )

    def release(ep):
        env = adapter.make_env("v2", assignment=lambda: ep)
        _, info = env.reset(
            seed=ep.physical_id, options={"scenario_id": ep.physical_id}
        )
        pose(env, depth=8.0, gap=(6.5, 0.0))
        *_, info2 = env.step(ZERO)
        record = info["final_reset"]
        assert record["policy_key"] == ep.key("policy_action")
        # Independent byte derivation, seeded with all eight little-endian words.
        raw = bytes.fromhex(
            sha256(
                canonical(["episode_shot", SHOT_DOMAIN, 37, ep.occurrence])
            ).hexdigest()
        )
        seed = [int.from_bytes(raw[i : i + 4], "little") for i in range(0, 32, 4)]
        generator = np.random.default_rng(seed)
        assert (
            info2["release"]["shot_rng"]["initial_state"]
            == generator.bit_generator.state
        )
        draw = generator.random()
        assert record["shot_key"] == raw.hex()
        z = info2["release"]["z"]
        assert z == adapter.z_quantile(draw)
        return z

    first = release(episodes[0])
    assert first != release(episodes[8])
    other = replace(episodes[0], opponent="pressure_actual", policy_domain="a" * 64)
    assert first == release(other)


@pytest.mark.parametrize(
    "options",
    [
        {"scenario_id": 38},
        {"scenario_id": True},
        {"scenario_id": 37.0},
        {"scenario_id": None},
    ],
)
def test_rejected_reset_charged_once_and_no_native_fallback(monkeypatch, options):
    calls = []
    schedule = iter([episode(), episode("direct"), episode("pressure_actual")])
    env = adapter.make_env(
        "v2", assignment=lambda: calls.append("attempt") or next(schedule)
    )
    native_reset = env.unwrapped.reset

    def reset(**kwargs):
        calls.append("native")
        return native_reset(**kwargs)

    monkeypatch.setattr(env.unwrapped, "reset", reset)
    assert not calls
    with pytest.raises(ValueError, match="scenario_id"):
        env.reset(options=options)
    with pytest.raises(ValueError, match="version"):
        env.reset()
    with pytest.raises(gym.error.ResetNeeded):
        env.step(ZERO)
    env.reset(options={"scenario_id": np.int64(37)})
    assert calls == ["attempt", "attempt", "attempt", "native"]


@pytest.mark.parametrize(
    "detail,depth,gap,uniform,steps",
    [
        ("pre_release_interception", 8.0, (0.0, 0.0), 0.5, 0),
        ("on_target_save", 8.0, (0.8, 0.0), 0.5, 0),
        ("off_target_contact", 8.0, (0.8, 0.0), 0.0001, 0),
        ("natural_miss", 8.0, (6.0, 6.0), 0.0001, 0),
        ("goal", 8.0, (6.0, 6.0), 0.5, 0),
        ("truncated", 8.0, (6.0, 6.0), 0.5, 159),
    ],
)
def test_raw_terminal_prefix_six_classes_and_serialization(
    detail, depth, gap, uniform, steps, monkeypatch
):
    env = start()
    pose(env, depth=depth, gap=gap, steps=steps)
    env.unwrapped.scenario = replace(env.unwrapped.scenario, target_y=np.float32(-0.75))
    draws = []
    monkeypatch.setattr(
        adapter._BalancedRelease, "_shot_uniform", lambda k: draws.append(k) or uniform
    )
    for _ in range(160):
        before = env.unwrapped._observation()
        successor, reward, terminated, truncated, info = env.step(ZERO)
        if terminated or truncated:
            break
    row = info["final_terminal"]
    assert row["detail"] == detail
    assert terminated == row["terminated"] == (detail != "truncated")
    assert truncated == row["truncated"] == (detail == "truncated")
    assert (
        reward
        == row["native_info"]["base_reward"]
        == {"goal": -1.0, "truncated": 0.0}.get(detail, 1.0)
    )
    assert (
        row["observed_flight"] == bool(before[12])
        and row["terminal_observation"] == successor.tolist()
    )
    # Standard JSON, including NumPy-origin geometry and raw bytes for independent readback.
    json.dumps(row, allow_nan=False)
    last = row["terminal_row"]
    assert last["state"]["shot"] == bool(before[12])
    assert last["observation"] == before.tolist()
    assert (
        last["next_state"] == row["state"]
        and last["next_observation"] == successor.tolist()
    )
    assert last["reward"] == reward and last["event_fraction"] == info["event_fraction"]
    raw = row["raw_prefix"]
    assert digest(canonical(raw)) == row["possession_prefix"]
    assert raw["shot_draws"] == len(draws) == int(detail != "pre_release_interception")
    assert len(raw["rows"]) == 1
    transition = raw["rows"][0]
    assert not transition["state"]["shot"] and transition["submitted_action"] == [
        0.0,
        0.0,
    ]
    assert transition["next_state"]["shot"] == (raw["release"] is not None)
    if raw["release"] is None:
        assert row["shot_fixed"] is None and row["on_target"] is None
    else:
        assert row["shot_fixed"]["outcome"] == {
            "natural_miss": "miss",
            "off_target_contact": "miss",
            "truncated": "truncated",
        }.get(detail, "goal")
        assert row["on_target"] == (
            detail not in ("natural_miss", "off_target_contact")
        )


def check_training_vec_env(wrap, version):
    """Actual learner wrapping entry point, exercised with a bounded synthetic schedule."""
    labels = (
        ("direct", "dribbling")
        if version == "v1"
        else ("fixed_actual", "pressure_actual")
    )
    callbacks = []

    def assignment():
        i = len(callbacks)
        ep = episode(labels[i % 2], 37, i)
        callbacks.append(ep)
        return ep

    env = adapter.make_env(version, assignment=assignment)
    vec = wrap(env)
    try:
        assert not callbacks
        vec.seed(3)
        opening = vec.reset()[0]
        assert len(callbacks) == 1 and opening.shape == (14,)
        # A genuine 160th-frame truncation, manufactured at the incoming state.
        pose(env, depth=8.0, gap=(6.0, 6.0), steps=159)
        obs, rewards, dones, infos = vec.step(ZERO[None, :])
        info = infos[0]
        assert dones[0] and rewards[0] == 0.0 and info["TimeLimit.truncated"]
        term = info["final_terminal"]
        assert term["truncated"] and term["raw_prefix"]["reset"]["episode"] == asdict(
            callbacks[0]
        )
        np.testing.assert_array_equal(
            info["terminal_observation"], term["terminal_observation"]
        )
        assert info["terminal_observation"][13] == 1 and obs[0, 13] == 0
        assert len(callbacks) == 2 and vec.reset_infos[0]["final_reset"][
            "episode"
        ] == asdict(callbacks[1])
        _, _, dones, _ = vec.step(ZERO[None, :])
        assert not dones[0] and len(callbacks) == 2 and env.unwrapped.state.steps == 1
    finally:
        vec.close()


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_sb3_training_wrapper(version):
    from stable_baselines3.common.base_class import BaseAlgorithm

    check_training_vec_env(BaseAlgorithm._wrap_env, version)
