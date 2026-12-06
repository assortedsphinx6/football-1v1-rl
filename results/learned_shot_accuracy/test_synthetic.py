"""Synthetic observations, hand-set mechanical states and fabricated outcome ledgers."""

import io
import sys
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run
from analysis import analyze, assignments
from football_rl.env import Scenario, State, bounded_action
from stable_baselines3 import SAC
import numpy as np
import pytest
import torch


def test_final_actor_parity():
    archive = run.source_file("native_evidence.zip")
    actors = run.load_panel()
    before = run.weights(actors)
    env = run.ShotAccuracyEnv(run.PitchConfig(**run.PITCH["pitch"]))
    native = SAC("MlpPolicy", env, device="cpu", seed=11, **run.PITCH["sac"])
    box = env.observation_space
    rng = np.random.default_rng(42)
    fixtures = np.vstack(
        (np.zeros(14), box.low, box.high, rng.uniform(box.low, box.high, (32, 14)))
    ).astype("float32")
    with torch.inference_mode(), zipfile.ZipFile(io.BytesIO(archive)) as z:
        for name, actor in actors.items():
            reference = native.policy.make_actor()
            data = z.read(name + "/actor-102400.pt")
            reference.load_state_dict(
                torch.load(io.BytesIO(data), weights_only=True, map_location="cpu")
            )
            reference.requires_grad_(False).eval()
            for obs in fixtures:
                expected = reference.predict(obs, deterministic=True)[0]
                actual = actor.predict(obs, deterministic=True)[0]
                assert actual.shape == (2,) and actual.dtype == np.float32
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(
                    bounded_action(actual), bounded_action(expected)
                )
    assert (
        len(actors) == 6 and run.weights(actors) == before and native.num_timesteps == 0
    )


def test_corrupt_checkpoint_rejected():
    with patch.object(run, "source_file", return_value=b"corrupted"):
        with pytest.raises(ValueError, match="archive digest"):
            run.load_panel()


def test_census():
    plan = list(assignments(run.REG))
    assert len(plan) == len(set(plan)) == 4608
    assert len({p[1] for p in plan}) == 256
    assert all(
        len({s for opp, s, _, _ in plan if opp == name}) == count
        for name, count in (("adaptive", 128), ("direct", 64), ("dribbling", 64))
    )


@pytest.mark.parametrize("intercept", [True, False])
def test_hand_set_possession_pair(intercept):
    rows = []
    for degree in (0, 4):
        env = run.ShotAccuracyEnv(
            run.PitchConfig(**run.PITCH["pitch"]),
            opponent="direct",
            sigma_degrees=degree,
        )
        # Explicit state, no empirical start or reset. At x=12 there are multiple possession steps.
        ball = np.array([12.0, 0.0])
        keeper = ball.copy() if intercept else np.array([24.0, 4.0])
        vel = np.array([5.0, 0.0])
        env.state = State(
            ball.copy(), vel.copy(), keeper, np.zeros(2), ball.copy(), vel.copy()
        )
        env.scenario_id = 0
        env.opponent_id = "direct"
        env.steering = None
        env.scenario = Scenario(12.0, 0.0, 5.0, 20.0, 9.0, 0.0)
        count = dict(steps=0)
        with patch("football_rl.shot_accuracy_env.standardized_draw", return_value=2.0):
            row = run.encounter(
                env,
                env._observation(),
                run.stationary,
                "test",
                count,
                run.REG["limits"],
            )
        assert row["steps"] == count["steps"]
        rows.append(row)
    assert rows[0]["prefix"] == rows[1]["prefix"]
    if intercept:
        assert rows[0]["detail"] == rows[1]["detail"] == "pre_release_interception"
    else:
        assert rows[0]["prefix"][0] > 1
        assert rows[0]["release"]["intended_y"] == rows[1]["release"]["intended_y"]
        assert rows[0]["release"]["realized_y"] != rows[1]["release"]["realized_y"]


def test_synthetic_analysis():
    reg = deepcopy(run.REG)
    reg["opponents"] = {"adaptive": [0, 4]}
    reg["bootstrap"]["draws"] = 1000
    rows = []
    for opp, sid, keeper, degree in assignments(reg):
        # Only the first fitted actor gains 2/4 starts. Other paired outcomes agree.
        saved = keeper == f"{reg['actors'][0]['seed']}/demo" and degree == 4 and sid < 2
        release = dict(
            origin=[0, 0],
            steps=1,
            time=0.05,
            intended_y=0,
            keeper=[0, 0],
            keeper_v=[0, 0],
            realized_y=0 if degree == 0 else 1,
            z=None if degree == 0 else 1,
        )
        rows.append(
            dict(
                opponent_id=opp,
                scenario_id=sid,
                keeper=keeper,
                sigma_degrees=degree,
                prefix=[1, "a"],
                shot=True,
                release=release,
                outcome="save" if saved else "goal",
                detail="on_target_save" if saved else "goal",
                on_target=True,
                base_reward=1 if saved else -1,
                steps=2,
                time=0.1,
                ball_x=1,
                ball_y=0,
                shot_fixed=dict(outcome="goal", time=0.1, point=[1, 0]),
            )
        )
    answer = analyze(rows, reg)
    p = answer["primary"]
    assert p["estimate_pp"] == pytest.approx(100 / 6)
    assert p["ci95_pp"][0] <= p["estimate_pp"] <= p["ci95_pp"][1]
    gains = answer["contrasts"]["adaptive/equal_pair"]
    assert gains["gain_0"]["prevention"]["estimate_pp"] == 0
    assert gains["gain_4"]["shot_fixed_goals_saved"]["estimate_pp"] == pytest.approx(
        100 / 6
    )
    assert answer["primary"]["unknown_truncation_bounds_pp"] == [p["estimate_pp"]] * 2
    with pytest.raises(ValueError, match="Incomplete"):
        analyze(rows[:-1], reg)
    with pytest.raises(ValueError, match="duplicate"):
        analyze(rows + [rows[0]], reg)
    rows[0]["prefix"] = [1, "b"]
    with pytest.raises(ValueError, match="path or action mismatch"):
        analyze(rows, reg)


@pytest.mark.parametrize("bad_prefix", [False, True])
def test_synthetic_worker_receipt(tmp_path, monkeypatch, bad_prefix):
    import json, time

    reg = deepcopy(run.REG)
    reg["opponents"] = {"adaptive": [0, 2]}
    reg["limits"].update(encounters=36, simulator_steps=36, min_free_bytes=0)
    reg["bootstrap"]["draws"] = 100
    out = tmp_path / "scientific-fixture"

    class Fixture:
        def __init__(self, pitch, opponent, contact_enabled, sigma_degrees):
            self.degree = sigma_degrees
            self.opponent = opponent

        def reset(self, seed, options):
            self.sid = seed
            return None, dict(opponent_id=self.opponent, scenario_id=self.sid)

    def fake_encounter(env, obs, policy, keeper, budget, limits):
        budget["steps"] += 1
        release = dict(
            origin=[0, 0],
            steps=0,
            time=0,
            intended_y=0,
            keeper=[0, 0],
            keeper_v=[0, 0],
            realized_y=0,
            z=0 if env.degree else None,
        )
        return dict(
            keeper=keeper,
            scenario_id=env.sid,
            opponent_id=env.opponent,
            sigma_degrees=env.degree,
            detail="goal",
            shot=True,
            on_target=True,
            release=release,
            shot_fixed=dict(outcome="goal", time=0.05, point=[1, 0]),
            outcome="goal",
            steps=1,
            time=0.05,
            ball_x=1,
            ball_y=0,
            base_reward=-1,
            prefix=[1, str(env.degree if bad_prefix else 0)],
        )

    monkeypatch.setattr(run, "OUTPUT", out)
    monkeypatch.setattr(run, "REG", reg)
    monkeypatch.setattr(run, "ShotAccuracyEnv", Fixture)
    monkeypatch.setattr(run, "encounter", fake_encounter)
    # The fake transition never calls these policies. Supply the registered panel names.
    actors = {f"{a['seed']}/{a['arm']}": torch.nn.Identity() for a in reg["actors"]}
    if bad_prefix:
        with pytest.raises(ValueError, match="behavior changed"):
            run.execute(actors, "fixture", time.monotonic())
        stopped = json.loads((out / "stopped.json").read_bytes())
        assert stopped["steps"] == stopped["completed"] == 2
        assert not (out / "complete.json").exists()
    else:
        run.execute(actors, "fixture", time.monotonic())
        complete = json.loads((out / "complete.json").read_bytes())
        assert complete["completed"] == complete["steps"] == 36
        assert complete["learning_updates"] == 0
        assert complete["pre_release_pairs"] == 18
        assert (
            json.loads((out / "results.json").read_bytes())["primary"]["estimate_pp"]
            == 0
        )
    with pytest.raises(FileExistsError):
        run.execute(actors, "fixture", time.monotonic())
