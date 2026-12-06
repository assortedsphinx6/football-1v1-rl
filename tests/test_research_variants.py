"""Manufactured mechanical fixtures. Physical starts and trajectories come from no bank."""

from dataclasses import asdict, replace
import importlib
import json
import subprocess

import gymnasium as gym
import numpy as np
import pytest

from football_rl.env import FootballEnv, Scenario
from football_rl.research import variants as v


def manufactured(env, monkeypatch, scenario_class=Scenario, *, gap=5.0, depth=13.0):
    monkeypatch.setattr(
        scenario_class,
        "from_id",
        classmethod(
            lambda cls, _sid, cfg: cls(cfg.length - depth, 0.0, 5.0, 20.0, 8.0, 1.2)
        ),
    )
    result = env.reset(seed=0, options={"scenario_id": 29})
    s = env.state
    env.state = replace(s, keeper=s.ball + [gap, 0.4], keeper_v=np.array([-1.5, 0.4]))
    return result


def equal_frame(a, b):
    np.testing.assert_array_equal(a[0], b[0])
    assert a[1:] == b[1:]


def compare_trajectory(native, adapted):
    for step in range(160):
        action = [-1.0, 0.5 if step % 5 else -0.8]
        a, b = native.step(action), adapted.step(action)
        equal_frame(a, b)
        for key, value in asdict(native.state).items():
            np.testing.assert_array_equal(value, getattr(adapted.state, key))
        if a[2] or a[3]:
            return a[-1]
    pytest.fail("Encounter exceeded the horizon")


def test_default_entry_points():
    assert type(v.make_env()) is FootballEnv
    assert gym.spec("Football1v1-v0").entry_point == "football_rl.env:FootballEnv"


@pytest.mark.parametrize("opponent", ["direct", "adaptive", "dribbling"])
def test_disabled_hooks_exact(opponent, monkeypatch):
    def unexpected(*args):
        pytest.fail("Disabled shot stream consumed")

    monkeypatch.setattr(v, "standardized_draw", unexpected)
    native = FootballEnv(opponent=opponent)
    adapted = v.make_env(v.Variant("shot-v1", opponent), scenario_ids=range(29, 30))
    equal_frame(manufactured(native, monkeypatch), manufactured(adapted, monkeypatch))
    compare_trajectory(native, adapted)


@pytest.mark.parametrize(
    "gap,depth,expected",
    [
        (0.1, 7.0, "overlap"),
        (1.0, 7.0, "mandatory"),
        (2.0, 13.0, "pressure"),
        (5.0, 13.0, "steer"),
    ],
)
@pytest.mark.parametrize("aim", ["direct", "adaptive"])
def test_combined_priority_and_no_action_leakage(
    monkeypatch, gap, depth, expected, aim
):
    records = []
    for action in ([-1.0, -1.0], [1.0, 1.0]):
        env = v.make_env(
            v.Variant("composition-fixture-v1", aim, 4, "A4"),
            scenario_ids=range(29, 30),
        )
        manufactured(env, monkeypatch, gap=gap, depth=depth)
        calls = []
        with monkeypatch.context() as m:
            for obj, name in [
                (v, "pressure_ttc"),
                (env.feint, "velocity"),
                (v, "standardized_draw"),
            ]:
                fn = getattr(obj, name)

                def traced(*args, fn=fn, name=name):
                    calls.append(name)
                    return fn(*args)

                m.setattr(obj, name, traced)
            _, _, term, _, info = env.step(action)
        assert (
            calls
            == {
                "overlap": [],
                "mandatory": ["standardized_draw"],
                "pressure": ["pressure_ttc", "standardized_draw"],
                "steer": ["pressure_ttc", "velocity"],
            }[expected]
        )
        if expected == "overlap":
            assert term and env.terminal_record(info)["shot_fixed"] is None
        if expected in ("mandatory", "pressure") and aim == "adaptive":
            release = env.release
            assert release.intended_y == v.adaptive_target(
                np.asarray(release.origin),
                np.asarray(release.keeper),
                env.config,
                env.scenario.target_y,
            )
        records.append((env.release, env.trigger_ttc, env.feint.mode))
    assert records[0] == records[1]


def test_reset_isolation_and_range(monkeypatch):
    env = v.make_env(v.Variant("feint-v1", arm="A4"), scenario_ids=range(29, 30))
    with pytest.raises(ValueError):
        env.reset()
    with pytest.raises(ValueError):
        env.reset(options={"scenario_id": 30})
    manufactured(env, monkeypatch)
    first = env.feint
    first.mode = "continue"
    manufactured(env, monkeypatch)
    assert env.feint is not first and env.feint.mode == "approach"
    assert env.feint.bait_sign == first.bait_sign
    with pytest.raises(ValueError):
        v.Variant("feint-v1", "adaptive", arm="A4")
    with pytest.raises(ValueError):
        v.make_env(v.Variant("shot-v1"), scenario_ids=range(940001000, 940001001))


@pytest.fixture(scope="module")
def historical(tmp_path_factory):
    # Load accepted module bytes in separate namespaces, without re-registering Gym IDs.
    directory = tmp_path_factory.mktemp("pinned-modules")
    modules = {}
    for study in ("shot", "pressure", "feint", "blind-uniform"):
        pin = v.VERSIONS[study + "-v1"]
        if subprocess.run(
            ["git", "cat-file", "-e", pin], capture_output=True
        ).returncode:
            pytest.skip(f"Full history required for independent adapter parity: {pin}")
        name = "r7_original_" + study.replace("-", "_")
        pkg = directory / name
        pkg.mkdir()
        files = ["env", "config", "opponents", "geometry"]
        files += (
            ["evaluation", "reactive_feint"]
            if study == "feint"
            else ["shot_accuracy", "shot_accuracy_env"]
        )
        if study == "blind-uniform":
            files.append("r3_aim")
        if study == "pressure":
            files.append("reactive_release")
        for f in files:
            (pkg / (f + ".py")).write_bytes(
                subprocess.check_output(
                    ["git", "show", f"{pin}:src/football_rl/{f}.py"]
                )
            )
        with pytest.MonkeyPatch.context() as m:
            m.syspath_prepend(str(directory))
            modules[study] = {f: importlib.import_module(f"{name}.{f}") for f in files}
    return modules


@pytest.mark.parametrize(
    "study,arm,sigma",
    [
        ("shot", "A0", 2),
        ("shot", "A0", 4),
        ("shot", "A0", 8),
        ("pressure", "A0", 0),
        ("pressure", "A0", 4),
        *(("feint", arm, 0) for arm in ("A0", "A1", "A2", "A3", "A4")),
    ],
)
def test_pinned_implementations(historical, monkeypatch, study, arm, sigma):
    modules = historical[study]
    opponent = "adaptive" if study == "pressure" else "direct"
    adapted = v.make_env(
        v.Variant(study + "-v1", opponent, sigma, arm),
        scenario_ids=range(29, 30),
        contact_enabled=False,
    )
    if study == "feint":
        frozen = json.loads(
            subprocess.check_output(
                [
                    "git",
                    "show",
                    v.VERSIONS["feint-v1"] + ":configs/reactive_feint_v1.json",
                ]
            )
        )
        feint = modules["reactive_feint"]
        config = feint.FeintConfig(**frozen["steering"])
        assert asdict(config) == asdict(v.FEINT_CONFIG)
        factory = (
            None
            if arm == "A0"
            else lambda sid, scenario: feint.FeintSteering(
                arm, sid, scenario, native.config, config
            )
        )
        native = modules["env"].FootballEnv(
            possession_steering_factory=factory, contact_enabled=False
        )
    elif study == "pressure":
        native = modules["reactive_release"].ReactiveReleaseEnv(
            timing="reactive", sigma_degrees=sigma, contact_enabled=False
        )
    else:
        native = modules["shot_accuracy_env"].ShotAccuracyEnv(
            sigma_degrees=sigma, contact_enabled=False
        )
    gap = 2.0 if study == "pressure" else 7.0
    equal_frame(
        manufactured(adapted, monkeypatch, gap=gap),
        manufactured(native, monkeypatch, modules["env"].Scenario, gap=gap),
    )
    info = compare_trajectory(native, adapted)
    if study != "feint":
        original = native.terminal_record(info)
        assert original == adapted.terminal_record(info)


@pytest.mark.parametrize(
    "rule,probs", [("uniform", None), ("matched", [0.45, 0.0, 0.0, 0.0, 0.55])]
)
def test_pinned_blind_aim_and_private_release(monkeypatch, historical, rule, probs):
    modules = historical["blind-uniform"]
    native = modules["r3_aim"].AimEnv(
        modules["config"].PitchConfig(), rule, 1970200000, probs
    )
    adapted = v.make_env(
        v.Variant(f"blind-{rule}-v1", aim_probabilities=probs),
        scenario_ids=range(29, 30),
    )
    equal_frame(
        manufactured(adapted, monkeypatch, gap=13),
        manufactured(native, monkeypatch, modules["env"].Scenario, gap=13),
    )
    calls = []
    original = v.blind_target

    def traced(cfg, sid, probabilities):
        assert (
            adapted.state.time >= 0
            and cfg.length - adapted.state.ball[0] <= adapted.scenario.release_distance
        )
        calls.append(sid)
        return original(cfg, sid, probabilities)

    monkeypatch.setattr(v, "blind_target", traced)
    info = compare_trajectory(native, adapted)
    assert calls == [29]
    assert native.terminal_record(info) == adapted.terminal_record(info)


def test_blind_compatibility_and_frozen_config():
    with pytest.raises(ValueError):
        v.Variant(
            "blind-matched-v1", aim_probabilities=[0.2, 0.2, 0.2, 0.1, float("nan")]
        )
    with pytest.raises(ValueError):
        v.Variant("blind-uniform-v1", sigma_degrees=4)
    cfg = v.PitchConfig(**json.loads(json.dumps(asdict(v.PitchConfig()))))
    v.make_env(v.Variant(), scenario_ids=range(29, 30), config=cfg)
    with pytest.raises(ValueError):
        v.make_env(v.Variant(), scenario_ids=range(29, 30), config=replace(cfg, dt=0.1))


def test_a4_switch_uses_prior_commitment(monkeypatch, historical):
    """Drive bait, then observed lateral commitment through both steering implementations."""
    pinned = historical["feint"]["reactive_feint"]
    env = v.make_env(v.Variant("feint-v1", arm="A4"), scenario_ids=range(29, 30))
    manufactured(env, monkeypatch, gap=7, depth=18)
    native = pinned.FeintSteering(
        "A4", 29, env.scenario, env.config, pinned.FeintConfig(**asdict(v.FEINT_CONFIG))
    )
    sign = native.bait_sign
    for step in range(10):
        keeper_v = (-1.6, 0.0 if step < 6 else 2.0 * sign)
        args = ((7.0, 0.0), (5.0, 0.0), (14.0, 0.0), keeper_v, step, step * 0.05, 0.05)
        np.testing.assert_array_equal(env.feint.velocity(*args), native.velocity(*args))
        assert env.feint.mode == native.mode
        if step == 0:
            assert env.feint.mode == "bait"
    assert (
        env.feint.mode == "reverse" and env.feint.switch_step == native.switch_step == 6
    )


def test_crossed_phase_controllers(monkeypatch):
    from football_rl.research.controllers import phase_action

    def rollout(before, after, *, native=False, gap=15):
        env = v.make_env(v.Variant("shot-v1"), scenario_ids=range(29, 30))
        manufactured(env, monkeypatch, gap=gap, depth=13)
        obs = env._observation()
        rows = []

        def policy(label):
            def act(o):
                assert o.shape == (14,)
                rows.append((label, bool(o[12]), o.tobytes()))
                return [-0.5, 0.1] if label == "L" else [0.2, -0.6]

            return act

        while True:
            action = (
                policy(before)(obs)
                if native
                else phase_action(obs, policy(before), policy(after))
            )
            obs, r, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                return rows, info

    for x, y in [("L", "A"), ("A", "L")]:
        same = rollout(x, x)
        assert same == rollout(x, x, native=True)
        rows, _ = rollout(x, y)
        assert [r for r in rows if not r[1]] == [r for r in same[0] if not r[1]]
        assert any(r[1] for r in rows) and all(
            label == (y if shot else x) for label, shot, _ in rows
        )
    rows, info = rollout("L", "A", gap=0.1)
    assert len(rows) == 1 and rows[0][0] == "L" and info["outcome"] == "interception"
