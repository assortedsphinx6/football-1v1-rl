from dataclasses import replace

import numpy as np
import pytest

from football_rl import FootballEnv, PitchConfig
from football_rl.geometry import contact_fraction, field_crossing


@pytest.mark.parametrize(
    "start, delta, expected",
    [
        ((0, 0), (0, 0), 0),
        ((0.7, 0), (1, 0), 0),
        ((-2, 0), (4, 0), 0.325),
        ((-2, 0.7), (4, 0), 0.5),
        ((-2, 0.70001), (4, 0), None),
        ((-2, 0.69999), (4, 0), (2 - np.sqrt(0.7**2 - 0.69999**2)) / 4),
        ((3, 0), (0, 0), None),
        ((-2, 0), (-1, 0), None),
        ((-2, 0), (1, 0), None),
        ((-1.7, 0), (1, 0), 1),
    ],
)
def test_swept_disc(start, delta, expected):
    actual = contact_fraction(np.array(start), np.array(delta), 0.7)
    if expected is None:
        assert actual is None
    else:
        assert actual == pytest.approx(expected)


def flying(ball, velocity, keeper=(23.5, 0), *, config=None):
    env = FootballEnv(config)
    env.reset(seed=8)
    env.state = replace(
        env.state,
        shot=True,
        ball=np.array(ball, dtype=float),
        ball_v=np.array(velocity, dtype=float),
        attacker_v=np.zeros(2),
        keeper=np.array(keeper, dtype=float),
    )
    return env


@pytest.mark.parametrize(
    "offset, outcome", [(-0.03, "save"), (0, "goal"), (0.03, "goal")]
)
def test_chronological_goal_and_contact(offset, outcome):
    # At u=.8 the ball is at (25,0). The unshifted keeper is exactly R away and closing.
    y = np.sqrt(0.7**2 - 0.5**2) + offset
    env = flying((24.8, -0.6), (5, 15), (24.5, y))
    _, reward, term, trunc, info = env.step([0, 0])
    assert term and not trunc and info["outcome"] == outcome
    assert reward == (1 if outcome == "save" else -1)
    if outcome == "save":
        assert info["ball_x"] < 25 and info["event_fraction"] < 0.8
        assert info["keeper_distance"] == pytest.approx(0.7)
    else:
        assert info["ball_x"] == pytest.approx(25)
        assert info["ball_y"] == pytest.approx(0, abs=1e-12)
        assert info["event_fraction"] == pytest.approx(0.8)
        assert info["time"] == pytest.approx(0.04)


def test_moving_keeper_catches_shot_between_disjoint_endpoints():
    env = flying((21.96, 0.899), (25, 0), (22.6, 0.48))
    env.state = replace(env.state, keeper_v=np.array([0.0, -4.5]))
    r = env.state.ball - env.state.keeper
    delta = np.array([1.25, 0.225])
    assert np.linalg.norm(r) > 0.7 and np.linalg.norm(r + delta) > 0.7
    _, _, term, _, info = env.step([0, -1])
    assert term and info["outcome"] == "save"
    assert info["keeper_distance"] == pytest.approx(0.7)
    assert 0 < info["event_fraction"] < 1
    assert env.state.keeper[1] == pytest.approx(0.48 - 4.5 * info["time"])


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize(
    "offset, outcome", [(-1e-9, "goal"), (0, "miss"), (1e-9, "miss")]
)
def test_strict_goal_opening_and_rewards(sign, offset, outcome):
    c = PitchConfig()
    env = flying((24.8, sign * (c.goal_half_width + offset)), (15, 0))
    obs, reward, term, trunc, info = env.step([0, 0])
    assert env.observation_space.contains(obs)
    assert (info["outcome"], reward, term, trunc) == (
        outcome,
        -1 if outcome == "goal" else 1,
        True,
        False,
    )
    assert info["ball_x"] == pytest.approx(c.length)


@pytest.mark.parametrize(
    "ball, velocity, expected",
    [
        ((20, 11.9), (5, 5), (20.1, 12)),
        ((20, -11.9), (5, -5), (20.1, -12)),
        ((0.25, 0), (-10, 0), (0, 0)),
        ((24.9, 11.99), (10, 5), (24.92, 12)),
    ],
)
def test_other_field_exits(ball, velocity, expected):
    env = flying(ball, velocity)
    _, reward, term, trunc, info = env.step([0, 0])
    assert (info["outcome"], reward, term, trunc) == ("miss", 1, True, False)
    np.testing.assert_allclose(env.state.ball, expected)


def test_interpolated_goal_height_and_wall_motion():
    # The extrapolated endpoint is outside the posts, the crossing is inside.
    env = flying((24.9, 3.5), (10, 10))
    info = env.step([0, 0])[-1]
    assert info["outcome"] == "goal" and info["ball_y"] == pytest.approx(3.6)
    for delta in ([1, 0], [1, -1]):
        assert (
            field_crossing(np.array([10.0, 12.0]), np.array(delta), PitchConfig())
            is None
        )


def test_contact_wins_exact_miss_tie():
    c = PitchConfig()
    y = c.goal_half_width
    env = flying((24.8, y - 0.6), (5, 15), (24.5, y + np.sqrt(0.7**2 - 0.5**2)))
    # Use a clearly wide shot to isolate a miss/contact tie from post-roundoff.
    env.state = replace(
        env.state, ball=env.state.ball + [0, 0.2], keeper=env.state.keeper + [0, 0.2]
    )
    assert env.step([0, 0])[-1]["outcome"] == "save"


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("side,expected", [(-1, "goal"), (0, "miss"), (1, "miss")])
def test_multistep_direct_shot_at_post_to_one_ulp(sign, side, expected):
    env = FootballEnv(contact_enabled=False)
    post = env.config.goal_half_width
    target = sign * (
        np.nextafter(post, -np.inf if side < 0 else np.inf) if side else post
    )
    for i in range(12):
        env.reset(options={"scenario_id": i})
        env.scenario = replace(env.scenario, target_y=target)
        while env.state.outcome == "ongoing":
            info = env.step([0, 0])[-1]
        assert info["outcome"] == expected
        assert info["ball_x"] == env.config.length and info["ball_y"] == target
