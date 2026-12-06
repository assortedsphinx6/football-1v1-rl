"""Known-intention endpoint law and the R3c incoming-velocity keeper forecast."""

from functools import lru_cache
from math import atan2, pi, radians
from statistics import NormalDist

import numpy as np

NORMAL = NormalDist()
LOW = NORMAL.cdf(-3)
MASS = NORMAL.cdf(3) - LOW


def z_quantile(p):
    return NORMAL.inv_cdf(LOW + MASS * p)


def endpoint_probability(by, depth, target, sigma_deg, half_goal):
    theta = atan2(target - by, depth)
    sigma = radians(sigma_deg)
    if depth <= 0 or sigma < 0 or abs(theta) + 3 * sigma >= pi / 2:
        raise ValueError("Forward flight required throughout support")
    if not sigma:
        return float(abs(target) < half_goal)

    def cdf(y):
        z = np.clip((atan2(y - by, depth) - theta) / sigma, -3, 3)
        return (NORMAL.cdf(z) - LOW) / MASS

    return cdf(half_goal) - cdf(-half_goal)


@lru_cache(maxsize=8)
def angular_nodes(n):
    return np.array([z_quantile((i + 0.5) / n) for i in range(n)])


def forecast(ball, keeper, keeper_v, clock, pitch, targets, angles=64, speeds=16):
    """Columns are P(goal), P(contact), P(on target). Integrate shot speed and error.

    Between wall hits the forecast keeper follows one constant velocity. Evaluate
    the first relative-disc entry in each interval analytically. A legal plane
    crossing wins a tie; an off-target boundary loses a contact tie.
    """
    bx, by = ball
    kx, ky = keeper
    dx, dy = keeper_v
    depth = pitch.length - bx
    theta = np.arctan2(np.asarray(targets) - by, depth)
    sigma = radians(4)
    if depth <= 0 or np.max(abs(theta)) + 3 * sigma >= pi / 2:
        raise ValueError("Forward support violated")
    bearing = theta[:, None, None] + sigma * angular_nodes(angles)[None, :, None]
    low, high = pitch.shot_speed
    speed = low + (np.arange(speeds) + 0.5) * (high - low) / speeds
    vx, vy = np.cos(bearing) * speed, np.sin(bearing) * speed
    t_plane = depth / vx
    t_side = np.divide(
        np.where(vy > 0, pitch.half_width, -pitch.half_width) - by,
        vy,
        out=np.full_like(vy, np.inf),
        where=vy != 0,
    )
    end = np.minimum(np.minimum(t_plane, t_side), pitch.horizon - clock)
    mouth = abs(by + depth * np.tan(bearing)) < pitch.goal_half_width
    would_score = mouth & (t_plane <= t_side) & (t_plane <= pitch.horizon - clock)
    bounds = [pitch.keeper_x_bounds, (-pitch.half_width, pitch.half_width)]
    stops = [
        max(0.0, ((limits[1] if v > 0 else limits[0]) - q) / v) if v else np.inf
        for q, v, limits in zip(keeper, keeper_v, bounds)
    ]
    wall_times = sorted({t for t in stops if np.isfinite(t) and t > 0})
    hit = np.zeros_like(vx, dtype=bool)
    start = 0.0
    for wall in [*wall_times, np.inf]:
        if start > end.max():
            break
        dt = np.maximum(0.0, np.minimum(end, wall) - start)
        x0 = np.clip(kx + start * dx, *bounds[0])
        y0 = np.clip(ky + start * dy, *bounds[1])
        rx, ry = bx + start * vx - x0, by + start * vy - y0
        ux = vx - (dx if start < stops[0] else 0.0)
        uy = vy - (dy if start < stops[1] else 0.0)
        norm = ux * ux + uy * uy
        approach = -(rx * ux + ry * uy)
        outside = rx * rx + ry * ry - pitch.reach**2
        disc = approach**2 - norm * outside
        denom = approach + np.sqrt(np.maximum(disc, 0))
        root = np.divide(outside, denom, out=np.full_like(vx, np.inf), where=denom > 0)
        root = np.where(
            outside <= 1e-12,
            0.0,
            np.where((disc >= -1e-12 * norm) & (approach > 0), root, np.inf),
        )
        at = start + root
        tol = pitch.dt * 1e-12
        hit |= (start <= end) & (root <= dt + tol) & (~would_score | (at < end - tol))
        start = wall
    return np.column_stack(
        (
            (would_score & ~hit).mean(axis=(1, 2)),
            hit.mean(axis=(1, 2)),
            mouth.mean(axis=(1, 2)),
        )
    )
