"""Offline Section 8 readiness checks using literal and synthetic evidence only."""

from dataclasses import replace
from io import BytesIO
import json

import numpy as np
import pytest

from football_rl import PitchConfig
from football_rl.env import Scenario, State
from football_rl import reactive_feint_section8 as runner
from football_rl.reactive_feint_summary import summarize
from football_rl.reactive_feint_trace import TRACE_SIZE, iter_records, pack_transition


def test_registration_and_release_fail_closed(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("Offline validation attempted to construct the simulator")

    monkeypatch.setattr(runner, "FootballEnv", forbidden)
    manifest = runner.seal()
    keys = runner.planned_keys()
    assert len(keys) == len(set(keys)) == 12000
    assert keys[0] == (1980100000, "A0", "stationary")
    assert keys[5] == (1980100000, "A0", "cautious")
    assert keys[-1] == (1980100399, "A4", "cautious")
    assert manifest["registration"]["max_total_steps"] == 1920000
    assert manifest["trace_bytes_per_step"] == 240
    approval = tmp_path / "invalid.json"
    approval.write_text("{}")
    output = runner.ROOT / runner.OUTPUT
    with pytest.raises(ValueError, match="Missing owner release"):
        runner.collect(approval, output)
    assert not output.exists()
    with pytest.raises(ValueError, match="registered output path"):
        runner.validate_release({}, manifest, tmp_path / "other")


def test_budget_rejects_wrong_order_limits_and_bank_before_dispatch():
    class Stub:
        bank = "development"
        scenario_id = 1980100000
        reset_calls = 0
        step_calls = 0

        def reset(self, **kwargs):
            self.reset_calls += 1

        def step(self, action):
            self.step_calls += 1

    files = [BytesIO() for _ in range(3)]
    registration = dict(max_resets=1, max_steps_per_reset=160, max_total_steps=960000)
    keys = runner.planned_keys()
    journal = runner.CollectionJournal(registration, keys, *files)
    env = Stub()
    with pytest.raises(ValueError, match="forbidden"):
        journal.start(keys[1])
    with pytest.raises(ValueError, match="forbidden"):
        journal.start((940001000, "A0", "stationary"))
    for sid in (940000000, 940000199, 1980099999, 1980100400):
        forbidden_key = (sid, "A0", "stationary")
        invalid_schedule = runner.CollectionJournal(registration, [forbidden_key], *files)
        with pytest.raises(ValueError, match="forbidden"):
            invalid_schedule.start(forbidden_key)
    journal.start(keys[0])
    with pytest.raises(ValueError, match="assigned ID"):
        journal.reset(env, keys[0][0])
    assert env.reset_calls == 0
    env.bank = None
    journal.reset(env, keys[0][0])
    with pytest.raises(ValueError, match="assigned ID"):
        journal.reset(env, keys[0][0])
    assert env.reset_calls == 1
    journal.episode_steps = 160
    with pytest.raises(ValueError, match="budget"):
        journal.step(env, np.zeros(2, dtype=np.float32))
    journal.episode_steps = 0
    journal.steps = 960000
    with pytest.raises(ValueError, match="budget"):
        journal.step(env, np.zeros(2, dtype=np.float32))
    assert env.step_calls == 0


def _state(attacker, keeper, *, attacker_v=(5.0, 0.0), keeper_v=(0.0, 0.0),
           ball=None, ball_v=None, **kwargs):
    def vector(pair):
        return np.array(pair, dtype=float)

    return State(vector(attacker), vector(attacker_v), vector(keeper), vector(keeper_v),
                 vector(attacker if ball is None else ball),
                 vector(attacker_v if ball_v is None else ball_v), **kwargs)


def _synthetic_goal():
    pitch = PitchConfig()
    scenario = Scenario(11.0, 0.0, 5.0, 20.0, 12.0, 3.0)
    states = [_state((11.0 + k * 0.25, 0.0), pitch.keeper_start,
                     time=k * pitch.dt, steps=k) for k in range(9)]
    release = states[-1]
    goal = np.array((25.0, 3.0))
    shoot = goal - release.ball
    flight = np.linalg.norm(shoot) / scenario.shot_speed
    velocity = shoot / flight
    for k in range(9, 22):
        time = min(k * pitch.dt, release.time + flight)
        terminal = k == 21
        endpoint = goal if terminal else release.ball + velocity * (time - release.time)
        states.append(_state(
            release.attacker, pitch.keeper_start, attacker_v=(0.0, 0.0),
            ball=endpoint, ball_v=velocity, steps=k, time=time, shot=True,
            outcome="goal" if terminal else "ongoing", target_y=scenario.target_y,
        ))
    return pitch, scenario, states


def test_synthetic_encounter_collection_and_trace_readback(monkeypatch):
    pitch, scenario, states = _synthetic_goal()
    registration, frozen, _, config = runner.load_registration()

    class Space:
        def contains(self, value):
            return isinstance(value, np.ndarray)

    class ScriptedInterface:
        bank = None
        observation_space = action_space = Space()
        possession_steering = None

        def __init__(self, *args, **kwargs):
            self.scenario = scenario

        def reset(self, *, options):
            self.scenario_id = options["scenario_id"]
            self.state = states[0]
            return np.zeros(14, dtype=np.float32), dict(
                scenario_id=self.scenario_id, opponent_id="direct",
            )

        def step(self, action):
            self.state = states[self.state.steps + 1]
            post = self.state
            terminated = post.outcome == "goal"
            reward = -1.0 if terminated else 0.0
            info = dict(scenario_id=self.scenario_id, steps=post.steps, shot=post.shot,
                        outcome=post.outcome, time=post.time, base_reward=reward)
            if terminated:
                pre = states[-2]
                info["event_fraction"] = (post.time - pre.time) / (21 * pitch.dt - pre.time)
            return np.zeros(14, dtype=np.float32), reward, terminated, False, info

    monkeypatch.setattr(runner, "FootballEnv", ScriptedInterface)
    key = runner.planned_keys()[0]
    trace, ledger, attempts = (BytesIO() for _ in range(3))
    journal = runner.CollectionJournal(registration, [key], trace, ledger, attempts)
    controls = {}
    row, _ = runner._encounter(key, journal, pitch, frozen, config, "synthetic", None, controls)
    assert journal.resets == 1 and journal.steps == 21
    assert row["release"]["step"] == 8
    assert row["outcome"] == "goal"
    assert row["trace_bytes"] == 21 * TRACE_SIZE
    assert json.loads(ledger.getvalue())["outcome"] == "goal"
    assert len(attempts.getvalue().splitlines()) == 2
    runner._validate_trace(BytesIO(trace.getvalue()), row, pitch, config)
    with pytest.raises(ValueError, match="Truncated transition"):
        runner._validate_trace(BytesIO(trace.getvalue()[:-1]), row, pitch, config)
    with pytest.raises(ValueError, match="Ledger outcome"):
        runner._validate_trace(BytesIO(trace.getvalue()), {**row, "outcome": "save"}, pitch, config)


def test_binary_roundtrip_uses_pre_step_and_distinct_flags():
    pre = _state((12.5, 0.1), (13.25, 0.1), time=0.4, steps=8)
    post = replace(pre, outcome="interception", steps=9, time=0.41)
    action = np.array((0.2, -0.4), dtype=np.float32)
    raw = pack_transition(pre, post, "bait", "reverse", 0.23, -0.02, action, True, False)
    record, = iter_records(BytesIO(raw))
    assert len(raw) == TRACE_SIZE == 240
    assert record["step"] == 8 and record["elapsed"] == pytest.approx(0.01)
    assert record["pre_mode"] == "bait" and record["post_mode"] == "reverse"
    assert record["outcome"] == "interception" and record["terminated"] and not record["truncated"]
    np.testing.assert_array_equal(record["pre_vectors"][2], pre.keeper)
    np.testing.assert_array_equal(record["action"], action)


def test_induction_subtracts_preexisting_momentum_and_handles_censoring():
    action = np.zeros(2, dtype=np.float32)
    original = [
        (_state((10.0, 0.0), (19.0, 0.0), keeper_v=(-1.4, 1.2 + 0.1 * k),
                steps=k, time=k * 0.05), action) for k in range(9)
    ]
    baited = original[:2] + [
        (replace(s, keeper_v=s.keeper_v + np.array((0, 0.2 * (s.steps - 1)))), action)
        for s, action in original[2:]
    ]
    result = runner._induction(original, baited, {"step": 1}, 1, 6)
    assert result["availability"] == "available"
    assert result["signed_a0_increment_m_s"] == pytest.approx(0.6)
    assert result["signed_a1_increment_m_s"] == pytest.approx(1.8)
    assert result["signed_increment_difference_m_s"] == pytest.approx(1.2)
    early = original[:3] + [(replace(original[3][0], outcome="interception"), None)]
    unavailable = runner._induction(early, baited, {"step": 1}, 1, 6)
    assert unavailable["availability"] == "a0_unavailable"
    assert unavailable["a0_status"] == "early_interception"
    assert "signed_increment_difference_m_s" not in unavailable


def test_paired_summary_incidence_bounds_and_missing_rows():
    ids = [3, 8, 99]
    rows = []
    for sid in ids:
        for arm in runner.ARMS:
            for keeper in runner.KEEPERS:
                outcome = "goal" if (arm == "A4" and sid != 99) or arm == "A1" else "interception"
                if arm == "A2" and sid == 99:
                    outcome = "truncated"
                rows.append(dict(
                    sid=sid, arm=arm, keeper=keeper, outcome=outcome, steps=16,
                    bait=None, switch=None, full_target=None, first_opposite=None,
                    release=dict(step=10, time_s=0.5, depth_m=10, ball_m=[15, 0.1])
                        if outcome == "goal" else None,
                    opposite_duration_s=0.0, opposite_displacement_m=0.0,
                    net_signed_displacement_m=None, interruption="synthetic",
                    induction={"availability": "no_bait"} if arm == "A1" else None,
                    possession_steps=9, cautious_radial_cap_steps=int(keeper == "cautious"),
                    cautious_lateral_cap_steps=0,
                ))
    summary = summarize(rows, ids, runner.ARMS, runner.KEEPERS, resamples=32)
    assert summary["primary"]["goal_difference_pp"] == pytest.approx(200 / 3)
    assert summary["primary"]["truncation_bounds_pp"] == pytest.approx([100 / 3, 200 / 3])
    assert summary["secondary"]["rush"]["A4_minus_A1"]["goal_difference_pp"] == pytest.approx(-100 / 3)
    assert summary["induction"]["rush"]["both_available"] == 0
    assert summary["cells"]["cautious"]["A4"]["cautious_caps"]["radial_step_rate"] == pytest.approx(1 / 9)
    assert not summary["activation"]["passed_registered_checks"]
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(rows[:-1], ids, runner.ARMS, runner.KEEPERS, resamples=8)
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(rows + [rows[0]], ids, runner.ARMS, runner.KEEPERS, resamples=8)
