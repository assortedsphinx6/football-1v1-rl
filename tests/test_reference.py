from dataclasses import replace

import numpy as np
import pytest

from football_rl.reference import (
    CONTACT_X,
    CONTACT_Y,
    FORWARD,
    KEEPER_X,
    ReferenceState,
    SineAttacker,
    advance,
    encounter,
    greedy_keeper,
)


@pytest.mark.parametrize(
    ("actions", "step", "outcome", "reward"),
    [
        ([0] * 90, 88, "save", 1),
        ([1] * 90, 90, "goal", -1),
        ([1] * 12 + [0] * 76 + [-1] * 2, 90, "goal", -1),
    ],
)
def test_audited_encounters(actions, step, outcome, reward):
    states = encounter(lambda s: actions[s.steps], lambda s: 0)
    np.testing.assert_array_equal(states[0].observation, [-0.75, 0, 0.75, 0, 0, 3])
    assert states[0].observation.dtype == np.float32
    assert all(s.reward == 0 for s in states[:-1])
    end = states[-1]
    assert (end.steps, end.outcome, end.reward) == (step, outcome, reward)
    assert end.x == pytest.approx(-0.75 + step * FORWARD)
    if actions[-1] == -1:
        assert states[-2].y == pytest.approx(0.18577777778)
        assert end.y == pytest.approx(0.16888888889)
        assert abs(end.x - KEEPER_X) < CONTACT_X and end.y < CONTACT_Y
    with pytest.raises(ValueError):
        advance(end, 0, 0)


@pytest.mark.parametrize("sign", [-1, 1])
def test_old_counter_reversal_threshold_and_wall(sign):
    s = ReferenceState()
    for a, i, theta, previous in zip(
        [0.8] * 3 + [-0.8] * 4,
        [1, 2, 3, 0, -1, -2, -3],
        [0, 0, 1, 0, 0, 0, 1],
        [0, 0, 0, 1, 0, 0, 0],
    ):
        new = advance(s, 0, sign * a)
        assert (new.streak, new.counter) == (sign * i, theta)
        assert new.keeper_y - s.keeper_y == pytest.approx(
            sign * a * 2 * FORWARD / 3 * (1 + 0.85 * previous)
        )
        s = new
    new = advance(s, 0, sign * -0.799999)
    assert (new.streak, new.counter) == (0, 0)
    near_wall = replace(
        s, keeper_y=0.999 * sign, streak=3 * sign, counter=4, y=0.999 * sign
    )
    wall = advance(near_wall, [8 * sign], [8 * sign])
    assert (wall.keeper_y, wall.y, wall.streak, wall.counter) == (sign, sign, 0, 0)
    saturated = advance(replace(s, streak=sign * 3, counter=2), 0, sign)
    assert (saturated.streak, saturated.counter) == (3 * sign, 3)


def test_strict_reference_edges():
    # Use the near x edge so the separate goal test cannot mask a contact test.
    x = KEEPER_X - CONTACT_X
    assert ReferenceState(x=x).outcome == "ongoing"
    assert ReferenceState(x=np.nextafter(x, -np.inf)).outcome == "ongoing"
    assert ReferenceState(x=np.nextafter(x, np.inf)).outcome == "save"
    for sign in (-1, 1):
        assert ReferenceState(x=KEEPER_X, y=sign * CONTACT_Y).outcome == "ongoing"
        assert (
            ReferenceState(x=KEEPER_X, y=sign * (CONTACT_Y - 1e-10)).outcome == "save"
        )
        assert (
            ReferenceState(x=KEEPER_X, y=sign * (CONTACT_Y + 1e-10)).outcome
            == "ongoing"
        )
    threshold = 0.77 - 1 / 64 - 0.001
    assert ReferenceState(x=threshold - 1e-10, y=1).outcome == "ongoing"
    assert ReferenceState(x=threshold + 1e-10, y=1).outcome == "goal"


def test_sine_and_sign_keeper():
    sine = SineAttacker.sample(np.random.default_rng(12))
    assert sine == SineAttacker.sample(np.random.default_rng(12))
    assert 0.8 <= sine.amplitude <= 1 and -2 <= sine.frequency <= 2
    s = ReferenceState(steps=23, y=-0.4, keeper_y=0.1)
    assert sine(s) == pytest.approx(
        sine.amplitude * np.sin(np.pi * sine.frequency * 23 / 90)
    )
    assert sine(ReferenceState()) == 0
    assert greedy_keeper(s) == -1 and greedy_keeper(ReferenceState()) == 0
