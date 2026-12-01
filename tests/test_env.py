from dataclasses import replace

import gymnasium as gym
from gymnasium.utils.env_checker import check_env as gym_check
import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env as sb3_check

from football_rl import FootballEnv, PitchConfig
from football_rl.evaluation import (
    evaluate,
    greedy,
    random_keeper,
    rollout,
    stationary,
    summarize,
)


def test_api_checkers():
    gym_check(gym.make("Football1v1-v0").unwrapped)
    sb3_check(FootballEnv(), warn=True)


def test_seeded_streams_and_reset_all_fields():
    a, b = FootballEnv(), FootballEnv()
    obs, info = a.reset(seed=12)
    np.testing.assert_array_equal(obs, b.reset(seed=12)[0])
    assert info["scenario_id"] == b.scenario_id and obs.dtype == np.float32
    np.testing.assert_allclose(
        obs[:4] * a.scales[:4], obs[8:12] * a.scales[8:12], rtol=1e-7
    )
    p = a.scenario
    assert 14 <= 25 - p.start_x <= 20 and abs(p.start_y) <= 5
    assert 3 <= p.dribble_speed <= 6 and 15 <= p.shot_speed <= 25
    assert 8 <= p.release_distance <= 12 and abs(p.target_y) <= 3.4
    assert (
        obs.shape == (14,)
        and a.action_space.shape == (2,)
        and a.action_space.dtype == np.float32
    )
    while a.state.outcome == "ongoing":
        a.step([0.2, 1])
    fresh_obs, fresh_info = a.reset()
    np.testing.assert_array_equal(fresh_obs, b.reset()[0])
    assert fresh_info["scenario_id"] != info["scenario_id"]
    assert (
        fresh_info["steps"] == 0 and fresh_info["time"] == 0 and not fresh_info["shot"]
    )
    assert fresh_info["base_reward"] == 0 and fresh_info["outcome"] == "ongoing"
    np.testing.assert_array_equal(
        obs, a.reset(options={"scenario_id": info["scenario_id"]})[0]
    )
    assert a.scenario == p
    assert a.reset(seed=13)[1]["scenario_id"] != info["scenario_id"]


@pytest.mark.parametrize(
    "bad", [0, [0], [[0, 0]], [0, 0, 0], [np.nan, 0], [np.inf, 1], ["0", "1"], [1j, 0]]
)
def test_invalid_action_is_atomic(bad):
    env = FootballEnv()
    env.reset(seed=0)
    s = env.state
    with pytest.raises(ValueError):
        env.step(bad)
    assert env.state is s


def test_clip_diagonal_acceleration_speed_and_reverse():
    a, b = FootballEnv(), FootballEnv()
    a.reset(seed=4)
    b.reset(seed=4)
    c = a.config
    for i in range(18):
        prior = a.state
        action = [-1, 1] if i < 12 else [1, -1]
        obs = a.step(action)[0]
        np.testing.assert_array_equal(obs, b.step(np.array(action) * 11)[0])
        s = a.state
        assert (
            np.linalg.norm(s.keeper_v - prior.keeper_v) <= c.keeper_accel * c.dt + 1e-12
        )
        assert np.linalg.norm(s.keeper_v) <= c.keeper_speed + 1e-12
        np.testing.assert_allclose(
            s.keeper - prior.keeper, c.dt * s.keeper_v, atol=1e-14
        )
        if i == 11:
            assert np.linalg.norm(s.keeper_v) == pytest.approx(c.keeper_speed)
            np.testing.assert_allclose(
                s.keeper_v, np.array(action) * c.keeper_speed / np.sqrt(2)
            )


@pytest.mark.parametrize("axis, sign", [(0, -1), (0, 1), (1, -1), (1, 1)])
def test_wall_projection_and_inward_recovery(axis, sign):
    env = FootballEnv()
    env.reset(seed=2)
    c = env.config
    wall = c.keeper_x_bounds[int(sign > 0)] if axis == 0 else c.half_width * sign
    pos, velocity = env.state.keeper.copy(), np.array([0.5, 0.5])
    pos[axis], velocity[axis] = wall - sign * 0.01, 3 * sign
    env.state = replace(env.state, keeper=pos, keeper_v=velocity)
    action = velocity / c.keeper_speed
    env.step(action)
    s = env.state
    assert s.keeper[axis] == wall and s.keeper_v[axis] == 0
    assert s.keeper_v[1 - axis] == pytest.approx(0.5)
    action[axis] *= -1
    env.step(action)
    assert sign * (env.state.keeper[axis] - wall) < 0


@pytest.mark.parametrize("deadline", [5, 0.10])
def test_attachment_first_eligible_release_and_constant_flight(deadline):
    env = FootballEnv(PitchConfig(dribble_deadline=deadline), contact_enabled=False)
    env.reset(seed=16)
    releases = 0
    while env.state.outcome == "ongoing":
        old = env.state
        eligible = (
            env.config.length - old.ball[0] <= env.scenario.release_distance
            or old.time >= deadline
        )
        obs, reward, term, trunc, info = env.step([0, 0])
        s = env.state
        assert env.observation_space.contains(obs) and np.isfinite(obs).all()
        assert s.shot == (old.shot or eligible)
        if s.shot:
            releases += int(not old.shot)
            np.testing.assert_array_equal(s.attacker, old.attacker)
            np.testing.assert_array_equal(s.attacker_v, [0, 0])
            assert s.ball_v[0] > 0 and np.linalg.norm(s.ball_v) == pytest.approx(
                env.scenario.shot_speed
            )
            if old.shot:
                np.testing.assert_array_equal(s.ball_v, old.ball_v)
            np.testing.assert_allclose(
                s.ball - old.ball, (s.time - old.time) * s.ball_v, atol=1e-14
            )
        else:
            np.testing.assert_array_equal(s.ball, s.attacker)
            np.testing.assert_array_equal(s.ball_v, s.attacker_v)
            assert s.attacker[1] == old.attacker[1]
        if not term:
            assert not trunc and reward == 0
    assert releases == 1 and reward == -1 and info["outcome"] == "goal"
    assert info["ball_y"] == pytest.approx(env.scenario.target_y)


@pytest.mark.parametrize("shot, expected", [(False, "interception"), (True, "save")])
def test_start_overlap_precedes_release(shot, expected):
    env = FootballEnv()
    env.reset(seed=1)
    p = np.array([21.0, 0])
    env.state = replace(
        env.state, keeper=p.copy(), ball=p.copy(), attacker=p.copy(), shot=shot
    )
    _, reward, term, trunc, info = env.step([1, 1])
    assert (info["outcome"], term, trunc, reward) == (expected, True, False, 1)
    assert info["shot"] == shot and info["time"] == 0 and info["event_fraction"] == 0
    np.testing.assert_array_equal(env.state.keeper, p)
    with pytest.raises(gym.error.ResetNeeded):
        env.step([0, 0])


def test_moving_dribble_interception_at_fraction():
    env = FootballEnv()
    env.reset(seed=8)
    p = np.array([13.0, 0.1])
    env.state = replace(
        env.state, attacker=p.copy(), ball=p.copy(), keeper=p + [0.75, 0]
    )
    env.scenario = replace(env.scenario, release_distance=8)
    info = env.step([0, 0])[-1]
    assert info["outcome"] == "interception" and 0 < info["event_fraction"] < 1
    np.testing.assert_allclose(env.state.ball, env.state.attacker)
    assert info["keeper_distance"] == pytest.approx(env.config.reach)


@pytest.mark.parametrize("horizon,steps", [(0.10, 2), (0.12, 3), (8.0, 160)])
def test_horizon_and_terminal_priority(horizon, steps):
    # Keep the attacker unresolved through the cap in this diagnostic scenario.
    c = PitchConfig(horizon=horizon, dribble_speed=(0.01, 0.01), dribble_deadline=9)
    env = FootballEnv(c)
    env.reset(seed=5)
    for _ in range(steps):
        obs, reward, term, trunc, info = env.step([0, 0])
    assert env.observation_space.contains(obs) and obs[-1] == 1
    assert (reward, term, trunc, info["outcome"], info["steps"]) == (
        0,
        False,
        True,
        "truncated",
        steps,
    )
    env.reset(seed=5)
    env.state = replace(
        env.state,
        shot=True,
        ball=np.array([24.9, 2.0]),
        ball_v=np.array([10.0, 0]),
        time=horizon - 0.01,
        steps=steps - 1,
        attacker_v=np.zeros(2),
    )
    _, reward, term, trunc, info = env.step([0, 0])
    assert (reward, term, trunc, info["outcome"]) == (-1, True, False, "goal")
    assert info["time"] == pytest.approx(horizon)


def test_mirrored_encounters():
    a, b = FootballEnv(), FootballEnv()
    a.reset(seed=55)
    b.reset(seed=55)
    mirror = np.array([1, -1])
    s = b.state
    b.state = replace(s, attacker=s.attacker * mirror, ball=s.ball * mirror)
    b.scenario = replace(
        b.scenario, start_y=-b.scenario.start_y, target_y=-b.scenario.target_y
    )
    while a.state.outcome == "ongoing":
        action = np.array([-0.3, np.sin(a.state.steps)])
        x = a.step(action)
        y = b.step(action * mirror)
        np.testing.assert_allclose(x[0], y[0] * np.r_[np.tile(mirror, 6), 1, 1])
        assert x[1:4] == y[1:4] and x[-1]["outcome"] == y[-1]["outcome"]


def test_rendering_preserves_state_and_future_rng():
    a, b = FootballEnv(render_mode="rgb_array"), FootballEnv()
    a.reset(seed=314)
    b.reset(seed=314)
    while a.state.outcome == "ongoing":
        if a.state.steps % 12 == 0:
            frame = a.render()
            assert frame.dtype == np.uint8 and frame.ndim == 3 and frame.shape[-1] == 3
            np.testing.assert_array_equal(frame, a.render())
        x, y = a.step([-0.5, 0.2]), b.step([-0.5, 0.2])
        np.testing.assert_array_equal(x[0], y[0])
        assert x[1:] == y[1:]
    assert a.reset()[1] == b.reset()[1]


def test_baselines_and_empty_goal_bank():
    c = PitchConfig()
    ids = range(20)
    bank = evaluate(c, ids, lambda i: stationary, contact_enabled=False)
    assert summarize(bank)["goals"] == len(ids)
    for factory in (
        lambda i: stationary,
        lambda i: greedy(c),
        lambda i: random_keeper(7, i),
    ):
        records = evaluate(c, ids, factory)
        assert records == list(reversed(evaluate(c, reversed(ids), factory)))
        totals = summarize(records)
        assert totals["truncations"] == totals["misses"] == 0
        assert totals["mean_resolved_return"] == pytest.approx(
            2 * totals["prevention"] - 1
        )
        trace = rollout(FootballEnv(c), factory(0), 0, record=True)
        assert len(trace.states) == trace.info["steps"] + 1


def test_policy_information_and_physical_greedy_direction():
    c = PitchConfig()
    env = FootballEnv(c)
    obs, info = env.reset(seed=19)
    np.testing.assert_allclose(
        obs * env.scales,
        np.r_[
            env.state.attacker,
            env.state.attacker_v,
            env.state.keeper,
            env.state.keeper_v,
            env.state.ball,
            env.state.ball_v,
            0,
            0,
        ],
        rtol=1e-7,
    )
    assert info["opponent_id"] == "direct"
    # Mask all future information by changing it while preserving the visible state.
    env.scenario = replace(
        env.scenario,
        target_y=-env.scenario.target_y,
        release_distance=c.release_distance[0],
    )
    np.testing.assert_array_equal(env._observation(), obs)
    offset = env.state.ball - env.state.keeper
    np.testing.assert_allclose(
        greedy(c)(obs), offset / np.linalg.norm(offset), atol=1e-7
    )
    np.testing.assert_array_equal(stationary(obs), [0, 0])
    first = random_keeper(7, 14)
    draws = np.array([first(obs) for _ in range(4)])
    replay = random_keeper(7, 14)
    np.testing.assert_array_equal(draws, [replay(obs) for _ in range(4)])
    assert draws.dtype == np.float32 and np.all(abs(draws) <= 1)
    assert len(np.unique(draws, axis=0)) == 4
