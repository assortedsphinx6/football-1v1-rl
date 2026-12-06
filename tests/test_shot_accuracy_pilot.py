"""Assignment arithmetic, reporting and disk readback on manufactured records."""

from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import numpy as np
import pytest

from football_rl.opponents import BANKS

spec = spec_from_file_location(
    "accuracy_pilot",
    Path(__file__).resolve().parents[1] / "results/shot_accuracy_v1/pilot.py",
)
pilot = module_from_spec(spec)
spec.loader.exec_module(pilot)


def small_registration():
    reg = deepcopy(pilot.REGISTRATION)
    reg["pilot_intervals"] = {
        "adaptive": [1890000020, 1890000022],
        "direct": [1890000030, 1890000031],
        "dribbling": [1890000040, 1890000041],
    }
    reg["adaptive_sensitivity_first_ids"] = 1
    reg["bootstrap"]["draws"] = 256
    reg["limits"]["encounters"] = 30
    return reg


def record(detail, d=4):
    struck = detail != "pre_release_interception"
    outside = detail in ("off_target_contact", "natural_miss")
    y = 4.0 if outside else 3.0
    contacted = detail in ("on_target_save", "off_target_contact")
    fixed = "miss" if outside else "goal"
    outcome = {"natural_miss": "miss", "pre_release_interception": "interception"}.get(
        detail, "save" if contacted else detail
    )
    if outcome == "truncated":
        fixed = outcome
    return dict(
        detail=detail,
        outcome=outcome,
        shot=struck,
        sigma_degrees=d,
        on_target=(not outside) if struck else None,
        base_reward=0 if outcome == "truncated" else (-1 if outcome == "goal" else 1),
        event_fraction=0.5,
        steps=3,
        time=0.12,
        ball_x=25.0,
        ball_y=y,
        release=(
            dict(
                origin=(15.0, 0.0),
                time=0.0,
                steps=0,
                intended_y=3.0,
                keeper=(22.0, 0.0),
                keeper_v=(0.0, 0.0),
                z=0.5 if d else None,
                realized_y=y,
            )
            if struck
            else None
        ),
        shot_fixed=dict(outcome=fixed, time=0.12, point=(25.0, y)) if struck else None,
    )


def test_registration_bounds_without_sampling_starts():
    reg = pilot.REGISTRATION
    plan = list(pilot.assignments(reg))
    assert len(plan) == len(set(plan)) == reg["limits"]["encounters"] == 4608
    assert (
        len(plan) * reg["limits"]["steps_per_encounter"]
        == reg["limits"]["simulator_steps"]
        == 737280
    )
    intervals = [range(*v) for v in reg["pilot_intervals"].values()]
    seen = set()
    for interval in intervals:
        for sid in interval:
            assert sid not in seen and sid not in range(
                *reg["mechanical_fixture_interval"]
            )
            assert all(sid not in bank for bank in BANKS.values())
            seen.add(sid)
    assert len(seen) == 640
    assert sum(o == "adaptive" and d == 4 and k == "rush" for o, _, d, k in plan) == 512
    assert (
        sum(o == "adaptive" and d == 8 and k == "angle" for o, _, d, k in plan) == 128
    )


def test_metric_denominators_reward_and_counterfactual():
    rows = [record(k) for k in pilot.DETAILS]
    result = pilot.summarize_cell(rows)
    for k in pilot.DETAILS:
        assert result[k] == 1
    assert (
        result["prevention_all_assigned"] == 4 / 6
        and result["prevention_resolved"] == 4 / 5
    )
    assert (
        result["active_defense_per_assigned"] == 2 / 6
        and result["mean_base_reward"] == 3 / 6
    )
    assert result["releases"] == 5 and result["on_target_per_release"] == 3 / 5
    assert result["on_target_save_rate"] == result["contact_per_resolved_shot"] == 1 / 2
    assert result["on_target_saves_per_resolved_shot"] == 1 / 4
    assert result["shot_fixed_goals_saved"] == 1
    result = pilot.summarize_cell([record("pre_release_interception")])
    assert result["on_target_per_release"] is result["on_target_save_rate"] is None
    assert result["contact_per_resolved_shot"] is None


def test_paired_analysis_truncation_and_integrity():
    reg = small_registration()
    rows = []
    for o, sid, d, k in pilot.assignments(reg):
        detail = "goal"
        if o == "adaptive" and d == 4:
            if k == "rush" and sid % 2 == 0:
                detail = "on_target_save"
            if k == "angle":
                detail = "truncated" if sid % 2 == 0 else "on_target_save"
        rows.append(dict(opponent_id=o, scenario_id=sid, keeper=k, **record(detail, d)))
    report = pilot.analyze(rows, reg)
    assert report == pilot.analyze(list(reversed(rows)), reg)
    primary = report["primary"]
    assert primary["estimate_pp"] == 0 and primary["interval_pp"] == [-100, 100]
    assert primary["truncation_bounds_pp"] == [-50, 0]
    assert primary["id_effect_counts"] == {"-2": 0, "-1": 1, "0": 0, "1": 1, "2": 0}
    for malformed in (rows[:-1], rows + [rows[0]]):
        with pytest.raises(ValueError):
            pilot.analyze(malformed, reg)
    rows[-1]["release"]["z"] = -0.5
    with pytest.raises(ValueError, match="Unpaired"):
        pilot.analyze(rows, reg)


def test_registered_writer_on_fake_one_step_env(tmp_path, monkeypatch):
    # Exercise the same CLI worker and output schema without simulating a start.
    class Manufactured:
        def __init__(self, config, *, opponent, sigma_degrees, contact_enabled):
            self.opponent, self.sigma = opponent, sigma_degrees

        def reset(self, *, options):
            self.sid = options["scenario_id"]
            return np.zeros(14), {}

        def step(self, action):
            return np.zeros(14), -1, True, False, {}

        def terminal_record(self, info):
            return dict(
                opponent_id=self.opponent,
                scenario_id=self.sid,
                **record("goal", self.sigma),
            )

    monkeypatch.setattr(pilot, "ShotAccuracyEnv", Manufactured)
    monkeypatch.setattr(pilot, "positioning_keeper", lambda *_: pilot.stationary)
    for var in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        monkeypatch.setenv(var, "1")
    reg, output = small_registration(), tmp_path / "fake"
    pilot.run(reg, output)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["encounters"] == summary["steps"] == 30
    assert summary["primary"]["constant_sample"]
    with pytest.raises(FileExistsError):
        pilot.run(reg, output)
    reg["limits"]["trace_bytes"] = 1
    with pytest.raises(RuntimeError, match="storage"):
        pilot.run(reg, tmp_path / "capped")
    assert not (tmp_path / "capped" / "summary.json").exists()
