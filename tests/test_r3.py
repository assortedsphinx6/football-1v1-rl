"""Only use separately designated synthetic fixture IDs for R3."""

from copy import deepcopy
import json
from itertools import product
import numpy as np
import pytest
import torch
from football_rl.r3_aim import AimEnv, blind_target, targets
from football_rl.reactive_release import ReactiveReleaseEnv
from football_rl.shot_accuracy_env import ShotAccuracyEnv
from football_rl.evaluation import stationary
from results.r3 import run
from results.r3.analysis import calibration, analyze_a, analyze_b, paired
from results.r3.panel import load, REG


def test_blind_and_empty_fallback():
    grid = targets(run.CFG)
    for n in range(5):
        assert blind_target(run.CFG, 1970010000, 1970200000, np.eye(5)[n]) == grid[n]
    assert calibration([], ["k"], grid)["k"]["probabilities"] == [0.2] * 5


@pytest.mark.parametrize("rule", ["direct", "adaptive"])
def test_aim_parity(rule):
    a = AimEnv(run.CFG, rule, 1970200000)
    b = ShotAccuracyEnv(run.CFG, opponent=rule)
    results = [
        run.encounter(e, 1970010000, stationary, dict(resets=0, steps=0), REG["a"])
        for e in (a, b)
    ]
    assert results[0] == results[1]


@pytest.mark.parametrize("study", ["a", "b"])
def test_fixture_census(study, tmp_path):
    torch.set_num_threads(1)
    spec = deepcopy(REG[study])
    f = spec["fixtures"][0]
    spec["assessment"] = [f + 1, f + 2]
    cfg = dict(REG, **{study: spec}, bootstrap_draws=200)
    policies, hashes = load(study, run.CFG)
    before = hashes()
    budget = dict(resets=0, steps=0, bytes=0, completed=0)
    if study == "a":
        spec["calibration"] = [f, f + 1]
        cal = run.census(study, "calibration", policies, spec, tmp_path, budget)
        fit = calibration(cal, spec["keepers"], targets(run.CFG))
        rows = run.census(study, "assessment", policies, spec, tmp_path, budget, fit)
        result = analyze_a(cfg, run.CFG, cal, rows)
        assert all(x["assigned"] == 1 for x in fit.values())
        assert all(
            r["release"]["intended_y"] in targets(run.CFG)
            for r in rows
            if r["shot"] and r["arm"] != "direct"
        )
        assert len(rows) == 32 and len(cal) == 8
    else:
        rows = run.census(study, "assessment", policies, spec, tmp_path, budget)
        result = analyze_b(cfg, rows)
        assert len(rows) == 36 and len(result["cells"]) == 36
        bad = list(rows)
        bad[0] = bad[1]
        with pytest.raises(AssertionError):
            analyze_b(cfg, bad)
    json.dumps(result, allow_nan=False)
    assert hashes() == before and sum(r["steps"] for r in rows) <= budget["steps"]


def test_signed_discordance():
    x = paired([1, 1, -1, 0], REG, "a")
    assert (x["pp"], x["positive"], x["negative"], x["equal"]) == (25.0, 2, 1, 1)
