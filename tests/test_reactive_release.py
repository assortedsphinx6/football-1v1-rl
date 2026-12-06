"""Hand-built mechanics, parent replay, and manufactured accounting. No pilot IDs reset."""

from dataclasses import fields, replace
from importlib import import_module
import subprocess

import numpy as np
import pytest

from football_rl.reactive_release import ReactiveReleaseEnv, pressure_ttc
from results.reactive_release_v1 import pilot


FIX = 1_900_000_000


def fixture(
    timing="reactive",
    sigma=0,
    depth=14.0,
    offset=(2.7, 0.0),
    velocity=(4.0, 0.0),
    contact=True,
):
    e = ReactiveReleaseEnv(timing=timing, sigma_degrees=sigma, contact_enabled=contact)
    e.reset(options={"scenario_id": FIX})
    p = np.array([25.0 - depth, 0.0])
    v = np.array(velocity)
    e.state = replace(
        e.state,
        ball=p,
        attacker=p.copy(),
        keeper=p + offset,
        ball_v=v,
        attacker_v=v.copy(),
        keeper_v=np.zeros(2),
    )
    e.scenario = replace(e.scenario, release_distance=8.0)
    return e


@pytest.mark.parametrize(
    "depth,offset,velocity,expected",
    [
        (14.0, (2.7, 0.0), (4.0, 0.0), 0.5),
        (14.000001, (2.0, 0.0), (4.0, 0.0), None),
        (14.0, (2.70001, 0.0), (4.0, 0.0), None),
        (13.0, (1.8, 0.7), (4.0, 0.0), 0.45),
        (13.0, (1.8, -0.7), (4.0, 0.0), 0.45),
        (13.0, (1.8, 0.70001), (4.0, 0.0), None),
        (13.0, (2.0, 0.0), (-4.0, 0.0), None),
        (13.0, (2.0, 0.0), (0.0, 0.0), None),
        (13.0, (2.0, 0.0), (0.0, 4.0), None),
        (13.0, (0.6, 0.0), (4.0, 0.0), None),
        (13.0, (1.6, 1.2), (3.2, 2.4), 0.325),
    ],
)
def test_pressure_geometry(depth, offset, velocity, expected):
    e = fixture(depth=depth, offset=offset, velocity=velocity)
    value = pressure_ttc(e.state, e.config)
    if expected is None:
        assert value is None
    else:
        assert value == pytest.approx(expected)


def test_relative_keeper_velocity_and_current_action():
    # Same incoming state gives the same decision even when current actions oppose.
    for vx, shot in ((1.0, True), (4.0, False), (6.0, False)):
        for action in ([-1.0, 0.0], [1.0, 0.0]):
            e = fixture(offset=(1.9, 0.0))
            e.state = replace(e.state, keeper_v=np.array([vx, 0.0]))
            obs, *_, info = e.step(action)
            assert e.state.shot is shot and bool(obs[12]) is shot
            assert "trigger_ttc" not in info and "release_reason" not in info


def test_fallback_and_overlap_priority(monkeypatch):
    def should_skip(*_):
        pytest.fail("Optional forecast evaluated on a mandatory or overlap step")

    for which in ("threshold", "deadline", "overlap"):
        e = fixture(
            depth=8.0 if which == "threshold" else 13.0,
            offset=(0.5, 0.0) if which == "overlap" else (2.0, 0.0),
        )
        if which == "deadline":
            e.state = replace(e.state, time=5.0, steps=100)
        monkeypatch.setattr(e, "_early_release", should_skip)
        e.step([0, 0])
        assert e.trigger_ttc is None
        if which == "overlap":
            assert e.state.outcome == "interception" and not e.state.shot
        else:
            assert e.state.shot


@pytest.mark.parametrize("degree", [0, 4])
def test_fixed_matches_independent_accepted_parent(degree, tmp_path, monkeypatch):
    parent = "6276ee0c954f88e7d13d76df6950c4bcafe8b1e7"
    package = tmp_path / "accepted_release_test"
    package.mkdir()
    (package / "__init__.py").touch()
    for name in (
        "env",
        "opponents",
        "geometry",
        "config",
        "shot_accuracy",
        "shot_accuracy_env",
    ):
        path = f"src/football_rl/{name}.py"
        (package / f"{name}.py").write_bytes(
            subprocess.check_output(["git", "show", f"{parent}:{path}"], cwd=pilot.ROOT)
        )
    monkeypatch.syspath_prepend(str(tmp_path))
    original = import_module("accepted_release_test.shot_accuracy_env").ShotAccuracyEnv
    a = original(opponent="adaptive", sigma_degrees=degree)
    b = ReactiveReleaseEnv(sigma_degrees=degree)
    for e in (a, b):
        e.reset(options={"scenario_id": FIX + 1})
    assert a._observation().tobytes() == b._observation().tobytes()
    while a.state.outcome == "ongoing":
        action = [-0.15, np.sin(a.state.steps)]
        x, *result = a.step(action)
        y, *actual = b.step(action)
        assert x.tobytes() == y.tobytes() and result == actual
        for f in fields(a.state):
            v, w = getattr(a.state, f.name), getattr(b.state, f.name)
            if isinstance(v, np.ndarray):
                assert v.tobytes() == w.tobytes()
            else:
                assert v == w
    original_row = a.terminal_record(result[-1])
    new_row = b.terminal_record(actual[-1])
    assert {k: new_row[k] for k in original_row} == original_row
    assert new_row["release_reason"] == "mandatory"


def test_noise_pairing_timing_and_fixed_shot():
    rows = {}
    for timing in ("fixed", "reactive"):
        for d in (0, 4):
            e = fixture(timing, d, contact=False)
            while e.state.outcome == "ongoing":
                _, _, _, _, info = e.step([0, 0])
            row = e.terminal_record(info)
            assert row["shot_fixed"]["outcome"] == row["outcome"]
            rows[timing, d] = row
            e.reset(options={"scenario_id": FIX + 1})
            assert e.trigger_ttc is e.incoming_ball_v is e.release is None
        a, b = rows[timing, 0], rows[timing, 4]
        assert a["release"]["origin"] == b["release"]["origin"]
        assert a["release"]["time"] == b["release"]["time"]
        assert a["release_reason"] == b["release_reason"]
        assert a["trigger_ttc"] == b["trigger_ttc"]
    a, b = rows["reactive", 4], rows["fixed", 4]
    assert a["release_reason"] == "pressure" and a["release_depth"] == 14
    assert (
        a["release"]["time"] < b["release"]["time"]
        and b["release_reason"] == "mandatory"
    )
    assert a["release"]["z"] == b["release"]["z"]
    assert a["incoming_ball_v"] == (4.0, 0.0)


def test_factorial_from_manufactured_rows():
    reg = dict(pilot.REG, adaptive_ids_half_open=[FIX, FIX + 2])
    rows = []
    for sid, t, d, k in pilot.assignments(reg):
        saved = sid == FIX and t == "reactive" and d == 4 and k == "angle"
        release = dict(
            steps=0,
            time=0.0,
            origin=[11.0, 0.0],
            keeper=[13.0, 0.0],
            keeper_v=[0.0, 0.0],
            intended_y=1.0,
            realized_y=1.0,
            z=0.1 if d else None,
        )
        rows.append(
            dict(
                scenario_id=sid,
                timing=t,
                sigma_degrees=d,
                keeper=k,
                opponent_id="adaptive",
                release=release,
                shot=True,
                release_reason="pressure" if t == "reactive" else "mandatory",
                trigger_ttc=0.4 if t == "reactive" else None,
                incoming_ball_v=[4.0, 0.0],
                release_depth=14.0,
                on_target=True,
                base_reward=1 if saved else -1,
                outcome="save" if saved else "goal",
                detail="on_target_save" if saved else "goal",
                shot_fixed=dict(outcome="goal", time=1.0, point=[25.0, 1.0]),
                time=1.0,
                ball_x=25.0,
                ball_y=1.0,
            )
        )
    r = pilot.analyze(rows, reg)
    assert r["interaction_pp"] == -50 and r["interval_pp"] == [-100.0, 0.0]
    cell = next(
        c
        for c in r["cells"]
        if (c["timing"], c["sigma_degrees"], c["keeper"]) == ("reactive", 4, "angle")
    )
    assert (
        cell["pressure"] == 2
        and cell["active_defense_per_assigned"] == 0.5
        and cell["shot_fixed_goals_saved"] == 1
    )
    with pytest.raises(ValueError):
        pilot.analyze(rows[:-1], reg)
    with pytest.raises(ValueError):
        pilot.analyze(rows + [rows[0]], reg)
    assert len(set(pilot.assignments(pilot.REG))) == 3072


def test_earlier_release_changes_interception_opportunity():
    records = []
    for timing in ("fixed", "reactive"):
        env = fixture(timing=timing)
        while env.state.outcome == "ongoing":
            *_, info = env.step([0, 0])
        records.append(env.terminal_record(info))
    fixed, early = records
    assert fixed["detail"] == "pre_release_interception" and fixed["shot_fixed"] is None
    assert early["release_reason"] == "pressure" and early[
        "trigger_ttc"
    ] == pytest.approx(0.5)
    assert early["release_depth"] == 14 and early["release"]["steps"] == 0
    assert (
        early["release"]["keeper_v"] == (0.0, 0.0) and early["shot_fixed"] is not None
    )


def test_registered_writer_on_hand_set_state(tmp_path, monkeypatch):
    import json

    class HandSet(ReactiveReleaseEnv):
        def reset(self, *, options):
            super().reset(options=options)
            p = np.array([11.0, 0.0])
            v = np.array([4.0, 0.0])
            self.state = replace(
                self.state,
                attacker=p.copy(),
                ball=p.copy(),
                attacker_v=v.copy(),
                ball_v=v.copy(),
                keeper=np.array([13.7, 0.0]),
                keeper_v=np.zeros(2),
            )
            self.scenario = replace(self.scenario, release_distance=8.0)
            return self._observation(), self._info()

    monkeypatch.setattr(pilot, "ReactiveReleaseEnv", HandSet)
    for name in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        monkeypatch.setenv(name, "1")
    limits = dict(pilot.REG["limits"], encounters=12)
    reg = dict(
        pilot.REG,
        adaptive_ids_half_open=[FIX, FIX + 1],
        bootstrap_draws=64,
        limits=limits,
    )
    out = tmp_path / "fixture"
    pilot.execute(reg, out)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["encounters"] == 12 and len(summary["cells"]) == 12
    rows = [
        json.loads(line) for line in (out / "encounters.jsonl").read_text().splitlines()
    ]
    assert summary["steps"] == sum(r["steps"] for r in rows)
    with pytest.raises(FileExistsError):
        pilot.execute(reg, out)
    reg["limits"] = dict(limits, total_steps=1)
    with pytest.raises(RuntimeError, match="Step limit"):
        pilot.execute(reg, tmp_path / "partial")
    receipt = json.loads((tmp_path / "partial" / "interruption.json").read_text())
    assert (
        receipt["step_calls_charged"] == receipt["resets_charged"] == 1
        and receipt["completed_rows"] == 0
    )
