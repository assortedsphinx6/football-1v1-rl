"""Actual scientific-driver fixtures. No scheduled physical scenario is reset."""

from dataclasses import asdict, replace
from pathlib import Path
import json
import numpy as np
import pytest
from football_rl.config import PitchConfig
from football_rl.env import Scenario
from football_rl.geometry import contact_fraction, first_event, field_crossing
from football_rl.opponents import adaptive_target
from football_rl.research import variants as v
from football_rl.research.strategic import aim_grid
from football_rl.research import strategic as science
from football_rl.research.strategic_forecast import forecast, angular_nodes, z_quantile
from plan import CFG, make, schedule
import worker

SID = CFG["physical_ids"]["mechanical_fixture"][0]
IDS = range(SID, SID + 1)


@pytest.fixture
def manufactured(monkeypatch):
    def setup(env, depth=13.0, gap=4.0, y=0.2):
        monkeypatch.setattr(
            Scenario,
            "from_id",
            classmethod(
                lambda cls, unused, c: cls(c.length - depth, y, 5.0, 20.0, 8.0, 1.2)
            ),
        )
        o, i = env.reset(seed=SID, options={"scenario_id": SID})
        env.state = replace(
            env.state,
            keeper=env.state.ball + [gap, 0.2],
            keeper_v=np.array([-1.5, 0.4]),
        )
        return o, i

    return setup


def actual(stage, aim="actual", arm="A0", timing="fixed", draw=0):
    return make(stage, (SID, "rush", aim, arm, timing, draw), fixture=True)


def compare(one, two, manufactured, **kw):
    a, i = manufactured(one, **kw)
    b, j = manufactured(two, **kw)
    np.testing.assert_array_equal(a, b)
    assert i == j
    for step in range(160):
        action = [-1.0, 0.5 if step % 5 else -0.8]
        a, *i = one.step(action)
        b, *j = two.step(action)
        np.testing.assert_array_equal(a, b)
        assert i == j
        for k, x in asdict(one.state).items():
            np.testing.assert_array_equal(x, getattr(two.state, k))
        if i[1] or i[2]:
            break
    else:
        pytest.fail("horizon")
    return one.terminal_record(i[-1]), two.terminal_record(j[-1])


@pytest.mark.parametrize("aim", ["actual", "direct"])
def test_disabled_and_mandatory_parity(manufactured, aim):
    name = "adaptive" if aim == "actual" else "direct"
    a, b = compare(
        actual("geometry", aim),
        v.make_env(v.Variant("shot-v1", name), scenario_ids=IDS),
        manufactured,
    )
    for key in b:
        assert a[key] == b[key]


@pytest.mark.parametrize("arm", ["A2", "A4"])
def test_steering_standalone(manufactured, arm):
    a, b = compare(
        actual("steering", "direct", arm),
        v.make_env(v.Variant("feint-v1", "direct", 0, arm), scenario_ids=IDS),
        manufactured,
        gap=8,
        depth=16,
    )
    for key in b:
        assert a[key] == b[key]


def test_standalone_pressure(manufactured):
    a, b = compare(
        actual("steering", timing="reactive"),
        v.make_env(v.Variant("pressure-v1", "adaptive"), scenario_ids=IDS),
        manufactured,
        gap=2,
    )
    assert (
        a["release_reason"] == b["release_reason"] == "pressure"
        and a["release"] == b["release"]
    )


@pytest.mark.parametrize("arm", ["A2", "A4"])
@pytest.mark.parametrize("timing", ["fixed", "reactive"])
def test_combined_driver_reference(manufactured, arm, timing, monkeypatch):
    reference = v.make_env(
        v.Variant("composition-fixture-v1", "adaptive", 0, arm), scenario_ids=IDS
    )
    if timing == "fixed":
        monkeypatch.setattr(v, "pressure_ttc", lambda *_: None)
    a, b = compare(
        actual("steering", arm=arm, timing=timing), reference, manufactured, gap=6
    )
    assert a["release"] == b["release"] and a["release_reason"] == b["release_reason"]


@pytest.mark.parametrize(
    "d,gap,event",
    [(7, 0.1, "overlap"), (7, 2, "mandatory"), (13, 2, "pressure"), (13, 7, "steer")],
)
def test_priority_current_action_isolation(manufactured, d, gap, event, monkeypatch):
    traces = []
    for cmd in ([-1.0, 1.0], [1.0, -1.0]):
        e = actual("steering", arm="A4", timing="reactive")
        manufactured(e, depth=d, gap=gap)
        calls = []
        with monkeypatch.context() as m:
            for obj, attr in [
                (science, "pressure_ttc"),
                (e, "_choose"),
                (e.feint, "velocity"),
                (science, "z_quantile"),
            ]:
                old = getattr(obj, attr)

                def wrapper(*a, _old=old, _name=attr, **kw):
                    calls.append(_name)
                    return _old(*a, **kw)

                m.setattr(obj, attr, wrapper)
            e.step(cmd)
        assert (
            calls
            == {
                "overlap": [],
                "mandatory": ["_choose"],
                "pressure": ["pressure_ttc", "_choose"],
                "steer": ["pressure_ttc", "velocity"],
            }[event]
        )
        traces.append((e.release, e.trigger_ttc, e.feint.mode))
    assert traces[0] == traces[1]


def test_aim_support_and_order(manufactured, monkeypatch):
    nominal = actual("geometry", "nominal")
    manufactured(nominal, depth=8, gap=1)
    s = nominal.state
    assert nominal._choose(s) == nominal._choose(replace(s, keeper=s.keeper + [0, 5]))
    assert nominal._choose(s) == adaptive_target(
        s.ball,
        np.array(nominal.config.keeper_start),
        nominal.config,
        nominal.scenario.target_y,
    )
    e = actual("risk", "risk")
    manufactured(e, depth=8, gap=2)
    expected = e._choose(e.state)
    # Changing latent execution speed cannot change a forecast based on its law.
    e.scenario = replace(e.scenario, shot_speed=15.0)
    assert expected == e._choose(e.state) and expected in aim_grid(e.config)
    seen = []
    with monkeypatch.context() as m:
        choose, draw = e._choose, science.z_quantile

        def mark(s):
            seen.append("choose")
            return choose(s)

        def error(u):
            seen.append("error")
            return draw(u)

        m.setattr(e, "_choose", mark)
        m.setattr(science, "z_quantile", error)
        e.step([0.0, 0.0])
    assert seen == ["choose", "error"]


@pytest.mark.parametrize("index", [0, 7])
def test_nested_noise_through_original_hook(manufactured, monkeypatch, index):
    expected = z_quantile(
        np.random.default_rng(
            [SID, CFG["rng_domains"]["nested_noise"][0] + index]
        ).random()
    )
    monkeypatch.setattr(v, "standardized_draw", lambda ignored: expected)
    a, b = compare(
        actual("risk", "actual", draw=index),
        v.make_env(v.Variant("shot-v1", "adaptive", 4), scenario_ids=IDS),
        manufactured,
        gap=8,
    )
    assert a["release"] == b["release"] and a["release"]["z"] == expected


@pytest.mark.parametrize(
    "ball,k,vel,clock",
    [
        ([15, 0], [23.5, 0], [0, 0], 1.0),
        ([12, 3], [17, 1], [-4, 1.5], 1.0),
        ([16, -3], [23, -2], [3.5, -2.5], 1.0),
        ([14, 8], [23.5, 11.8], [3, 3], 1.0),
        ([16, 0], [23.5, 0], [2, 0], 7.5),
    ],
)
def test_quadrature_and_scalar_contact(ball, k, vel, clock):
    c = PitchConfig()
    grid = aim_grid(c)
    small = forecast(ball, k, vel, clock, c, grid)
    large = forecast(ball, k, vel, clock, c, grid, 256, 64)
    assert np.max(abs(small - large)) <= CFG["fixture_max_probability_error"]
    # Independent scalar adjudication with the baseline contact and boundary solvers.
    a = np.asarray(ball, float)
    k0 = np.asarray(k, float)
    vel = np.array(vel)
    bounds = [c.keeper_x_bounds, (-12, 12)]
    stops = sorted(
        {
            max(0.0, ((lim[int(vv > 0)] - q) / vv))
            for lim, q, vv in zip(bounds, k0, vel)
            if vv
        }
    )
    for j, y in enumerate(grid):
        counts = np.zeros(3)
        for z in angular_nodes(8):
            theta = np.arctan2(y - a[1], 25 - a[0]) + np.deg2rad(4) * z
            endpoint = a[1] + (25 - a[0]) * np.tan(theta)
            for speed in [16.25, 18.75, 21.25, 23.75]:
                vel_ball = speed * np.array([np.cos(theta), np.sin(theta)])
                t = 0.0
                outcome = "truncated"
                for end in sorted(
                    {*[x for x in stops if 0 < x < 8 - clock], 8 - clock}
                ):
                    kk = lambda u: np.clip(k0 + vel * u, [13, -12], [24.5, 12])
                    origin = a + t * vel_ball
                    delta = (end - t) * vel_ball
                    hit = contact_fraction(
                        origin - kk(t), delta - (kk(end) - kk(t)), 0.7
                    )
                    _, outcome = first_event(
                        hit, field_crossing(origin, delta, c, endpoint), True
                    )
                    if outcome != "ongoing":
                        break
                    t = end
                counts += [outcome == "goal", outcome == "save", abs(endpoint) < 3.66]
        np.testing.assert_allclose(
            forecast(ball, k, vel, clock, c, grid, 8, 4)[j], counts / 32
        )


def test_r6_guard_identity(tmp_path, monkeypatch):
    # Exercise the actual scheduler [pid, creation-time] entry schema without a simulation.
    import os, psutil

    root = tmp_path / "checkout"
    d = tmp_path / "coordination/wave2/scheduler/events"
    d.mkdir(parents=True)
    monkeypatch.setattr(worker, "ROOT", root)
    monkeypatch.setattr(worker.torch, "get_num_threads", lambda: 1)
    monkeypatch.setattr(worker.torch, "get_num_interop_threads", lambda: 1)
    a = dict(
        kind="acquire", claim="fixture", job="r3-strategy", owner=[os.getppid(), 0]
    )
    ent = dict(
        kind="enter",
        claim="fixture",
        worker=[os.getpid(), psutil.Process().create_time()],
    )
    (d / "01.json").write_text(json.dumps(a))
    (d / "02.json").write_text(json.dumps(ent))
    assert worker.guard() == a
    ent["worker"][1] -= 1
    (d / "02.json").write_text(json.dumps(ent))
    with pytest.raises(ValueError):
        worker.guard()


def test_actual_schedule_and_refusal():
    assert [len(list(schedule(s))) for s in CFG["studies"]] == [4096, 2048, 1536]
    with pytest.raises(ValueError):
        make("risk", (SID, "rush", "risk", "A0", "fixed", 0))


@pytest.mark.parametrize("endpoint,expected", [(3.4, [1, 0, 1]), (3.8, [0, 1, 0])])
def test_forecast_contact_at_boundary_tie(endpoint, expected):
    # The keeper center lies precisely one reach radius beyond the plane point
    # in the approaching direction. The baseline gives only a legal goal priority.
    c = PitchConfig()
    k = [24.5, endpoint + np.sqrt(0.7**2 - 0.5**2)]
    score = forecast([23, -2], k, [0, 0], 1.0, c, [endpoint], 1, 1)[0]
    np.testing.assert_array_equal(score, expected)


def test_native_actors_and_terminal_pipeline(manufactured, monkeypatch):
    policies, ids = worker.load()
    original = ids()
    import torch

    with torch.inference_mode():
        for stage in CFG["studies"]:
            for k in CFG["studies"][stage]["keepers"]:
                arm = "A4" if stage == "steering" else "A0"
                aim = "risk" if stage == "risk" else "actual"
                key = (
                    SID,
                    k,
                    aim,
                    arm,
                    "reactive" if stage == "steering" else "fixed",
                    0,
                )
                env = make(stage, key, fixture=True)
                manufactured(env, depth=13, gap=2)
                debit = {"steps": 0}
                row = worker.episode(env, SID, policies[k], debit)
                assert (
                    len(json.dumps(row, allow_nan=False)) > 0
                    and row["steps"] == debit["steps"] <= 160
                )
    assert ids() == original
