"""Observation-only keepers and common-scenario evaluation."""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .env import FootballEnv, State, project_motion
from .geometry import TIME_ATOL, contact_fraction


def stationary(obs):
    return np.zeros(2, dtype=np.float32)


def greedy(config):
    """Full-speed pursuit in metres. All policies use the same env actuator."""
    position_scales = np.array([config.length, config.half_width])

    def act(obs):
        delta = (obs[8:10] - obs[4:6]) * position_scales
        distance = np.linalg.norm(delta)
        return (delta / distance if distance else delta).astype(np.float32)

    return act


def _unit(vector):
    return vector / max(np.linalg.norm(vector), 1e-12)


def flight_action(ball, ball_v, keeper, keeper_v, c):
    """Search constant commands aimed at future ball samples, one per physics step.

    Simulate each command with the shared actuator. Choose the earliest witnessed
    swept contact before the goal plane, or the smallest swept separation. Replan
    after one step. This finite command set is a feasible search, not an optimum.
    """
    if ball_v[0] <= 0 or ball[0] >= c.length:
        return _unit(ball - keeper)
    flight_time = min(c.horizon, (c.length - ball[0]) / ball_v[0])
    times = np.minimum(
        np.arange(1, int(np.ceil(flight_time / c.dt)) + 1) * c.dt, flight_time
    )
    points = ball + times[:, None] * ball_v
    points[:, 0] = np.clip(points[:, 0], *c.keeper_x_bounds)
    points[:, 1] = np.clip(points[:, 1], -c.half_width, c.half_width)
    directions = points - keeper
    commands = directions / np.maximum(
        np.linalg.norm(directions, axis=1, keepdims=True), 1e-12
    )
    commands = np.vstack((commands, [0, 0]))
    pos = np.broadcast_to(keeper, commands.shape)
    vel = np.broadcast_to(keeper_v, commands.shape)
    best_gap, best = np.inf, 0
    for i, t in enumerate(times):
        end, vel = project_motion(pos, vel, commands, c, c.dt)
        relative = ball + i * c.dt * ball_v - pos
        delta = c.dt * ball_v - (end - pos)
        stop = np.clip(t / c.dt - i, 0, 1)
        closest = np.clip(
            -(relative * delta).sum(axis=1) / np.maximum((delta**2).sum(axis=1), 1e-24),
            0,
            stop,
        )
        gaps = ((relative + closest[:, None] * delta) ** 2).sum(axis=1)
        contacts = []
        for j in np.flatnonzero(gaps <= c.reach**2 + 1e-12):
            u = contact_fraction(relative[j], delta[j], c.reach)
            if u is not None and (i + u) * c.dt < flight_time - TIME_ATOL * c.dt:
                contacts.append((u, j))
        if contacts:
            return commands[min(contacts)[1]]
        j = int(np.argmin(gaps))
        if gaps[j] < best_gap:
            best_gap, best = gaps[j], j
        pos = end
    return commands[best]


def positioning_keeper(config, style):
    """Rush leads the dribble by up to 1 s. Angle-aware tracks the post bisector.

    Bisector depth from goal is min(5 m, 0.35 times ball depth), clipped to
    keeper bounds. Both use observable flight and the same physical forecast.
    """
    if style not in ("rush", "angle"):
        raise ValueError(f"Unknown positioning style: {style}")
    c = config
    scale = np.array([c.length, c.half_width])
    speed_scale = max(c.shot_speed[1], c.dribble_speed[1])

    def act(obs):
        keeper, ball = obs[4:6] * scale, obs[8:10] * scale
        ball_v = obs[10:12].astype(float) * speed_scale
        if obs[12]:
            return flight_action(
                ball, ball_v, keeper, obs[6:8].astype(float) * c.keeper_speed, c
            ).astype(np.float32)
        if style == "rush":
            lead = min(
                1.0,
                np.linalg.norm(ball - keeper)
                / (c.keeper_speed + np.linalg.norm(ball_v)),
            )
            target = ball + lead * ball_v
        else:
            right = _unit(np.array([c.length, c.goal_half_width]) - ball)
            left = _unit(np.array([c.length, -c.goal_half_width]) - ball)
            bisector = right + left
            x = np.clip(
                c.length - min(5.0, 0.35 * (c.length - ball[0])), *c.keeper_x_bounds
            )
            target = np.array(
                [x, ball[1] + (x - ball[0]) * bisector[1] / max(bisector[0], 1e-12)]
            )
        target = np.clip(
            target,
            [c.keeper_x_bounds[0], -c.half_width],
            [c.keeper_x_bounds[1], c.half_width],
        )
        delta = target - keeper
        speed = min(c.keeper_speed, np.sqrt(2 * c.keeper_accel * np.linalg.norm(delta)))
        return (_unit(delta) * (speed / c.keeper_speed)).astype(np.float32)

    return act


def random_keeper(policy_seed, scenario_id):
    rng = np.random.default_rng(np.random.SeedSequence([policy_seed, scenario_id]))
    return lambda obs: rng.uniform(-1, 1, size=2).astype(np.float32)


@dataclass
class Episode:
    info: dict
    states: list[State]


def rollout(env, policy, scenario_id, *, record=False):
    obs, _ = env.reset(options={"scenario_id": scenario_id})
    states = [env.state] if record else []
    while True:
        obs, _, terminated, truncated, info = env.step(policy(obs))
        if record:
            states.append(env.state)
        if terminated or truncated:
            return Episode(info, states)


def evaluate(config, scenario_ids, policy_factory, *, contact_enabled=True, bank=None):
    """The factory creates fresh policy randomness per ID, independent of bank order."""
    env = FootballEnv(config, contact_enabled=contact_enabled, bank=bank)
    return [rollout(env, policy_factory(i), i).info for i in scenario_ids]


def summarize(records):
    counts = Counter(r["outcome"] for r in records)
    goals, saves, interceptions, misses, truncations = (
        counts[k] for k in ("goal", "save", "interception", "miss", "truncated")
    )
    resolved = goals + saves + interceptions + misses
    shots = [
        r for r in records if r["shot"] and r["outcome"] in ("save", "miss", "goal")
    ]
    return dict(
        episodes=len(records),
        goals=goals,
        saves=saves,
        interceptions=interceptions,
        misses=misses,
        truncations=truncations,
        steps=sum(r["steps"] for r in records),
        prevention=(saves + interceptions + misses) / resolved if resolved else None,
        conditional_save=saves / len(shots) if shots else None,
        mean_resolved_return=(
            (saves + interceptions + misses - goals) / resolved if resolved else None
        ),
    )
