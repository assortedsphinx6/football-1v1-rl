"""Release geometry and the shot-fixed counterfactual for shot-accuracy-v1."""

from dataclasses import dataclass
from math import atan2, pi, radians, tan
from statistics import NormalDist

import numpy as np

from ..geometry import field_crossing


SCALES_DEG = (0, 2, 4, 8)
SHOT_TAG = 0x53415631  # ASCII "SAV1". Neither opponent, policy nor scale is a seed.
_NORMAL = NormalDist()
_LOW, _HIGH = _NORMAL.cdf(-3), _NORMAL.cdf(3)


def standardized_draw(scenario_id):
    """One uniform variate, inverse transformed to N(0,1) conditional on |Z| <= 3."""
    rng = np.random.Generator(np.random.PCG64([scenario_id, SHOT_TAG]))
    return _NORMAL.inv_cdf(_LOW + (_HIGH - _LOW) * rng.random())


def noisy_target(ball, goal_x, intended_y, sigma_degrees, z):
    """Unbounded y on the goal plane. The registered pitch gives forward support."""
    depth = goal_x - ball[0]
    if depth <= 0 or sigma_degrees not in (2, 4, 8) or not -3 <= z <= 3:
        raise ValueError(
            "Expected positive release depth, a v1 noise scale and |Z| <= 3"
        )
    if z == 0:
        return intended_y
    angle = atan2(intended_y - ball[1], depth) + radians(sigma_degrees) * z
    if not -pi / 2 < angle < pi / 2:
        raise ValueError("Shot-accuracy-v1 requires forward flight")
    return float(ball[1] + depth * tan(angle))


@dataclass(frozen=True)
class Release:
    # Clock and positions before the release transition. Steps count completed steps.
    steps: int
    time: float
    origin: tuple[float, float]
    keeper: tuple[float, float]
    keeper_v: tuple[float, float]
    intended_y: float
    realized_y: float
    z: float | None


def shot_fixed_exit(release, ball_v, config):
    """Replay only the released ball, including the frozen fractional-step clock."""
    ball = np.array(release.origin)
    velocity = np.asarray(ball_v, dtype=float)
    steps, time = release.steps, release.time
    while time < config.horizon:
        steps += 1
        next_time = min(steps * config.dt, config.horizon)
        dt = next_time - time
        delta = dt * velocity
        crossing = field_crossing(ball, delta, config, release.realized_y)
        if crossing is not None:
            u, outcome, point = crossing
            return outcome, next_time if u == 1 else time + u * dt, tuple(point)
        ball = ball + delta
        time = next_time
    return "truncated", time, tuple(ball)
