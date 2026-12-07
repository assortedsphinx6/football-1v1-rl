"""Assigned final environments. Only the native 14-vector enters the policy.

Terminal info carries the raw possession prefix and its canonical SHA-256. Keep
the terminal info returned by step when using a vector environment: its native
environment may already have consumed the following assignment.
"""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict
from functools import lru_cache
from math import pi, radians
from statistics import NormalDist

import gymnasium as gym
import numpy as np

from ..env import FootballEnv
from ..opponents import adaptive_target
from .final_contract import Episode, Version
from .pressure import pressure_ttc
from .protocol import canonical, digest
from .shot import Release, noisy_target, shot_fixed_exit
from .variants import ResearchEnv

# Native R3 7b9f014, strategic_forecast.py (not on the common contract branch).
NORMAL = NormalDist()
LOW = NORMAL.cdf(-3)
MASS = NORMAL.cdf(3) - LOW


def z_quantile(p):
    return NORMAL.inv_cdf(LOW + MASS * p)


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


class _BalancedRelease(FootballEnv):
    # Use the accepted swept-event kernel directly. This class needs only its
    # possession hook; the outer factory supplies the native assigned reset.
    step = ResearchEnv.step

    def _shot_uniform(self):
        words = np.frombuffer(bytes.fromhex(self.shot_key), dtype="<u4")
        rng = np.random.Generator(np.random.PCG64(words))
        self.shot_rng = dict(
            numpy=np.__version__, initial_state=rng.bit_generator.state
        )
        return rng.random()

    def _choose(self, s):
        c, tie = self.config, self.scenario.target_y
        if self.episode.opponent != "fixed_risk":
            return adaptive_target(s.ball, s.keeper, c, tie)
        limit = min(c.target_y_limit, np.nextafter(c.goal_half_width, 0.0))
        grid = np.linspace(-limit, limit, 5)
        scores = forecast(s.ball, s.keeper, s.keeper_v, s.time, c, grid)[:, 0]
        tied = np.flatnonzero(scores >= scores.max() - 1e-12)
        return float(grid[tied[0 if tie < 0 else -1]])

    def _possession(self, s, dt):
        c = self.config
        mandatory = (
            c.length - s.ball[0] <= self.scenario.release_distance
            or s.time >= c.dribble_deadline
        )
        if not mandatory:
            if self.episode.opponent == "pressure_actual":
                self.trigger_ttc = pressure_ttc(s, c)
            if self.trigger_ttc is None:
                return False, s.target_y, s.attacker_v, s.ball_v

        intended = self._choose(s)
        z = z_quantile(self._shot_uniform())
        self.shot_draws += 1
        actual = noisy_target(s.ball, c.length, intended, 4, z)
        self.release = Release(
            s.steps,
            s.time,
            tuple(s.ball),
            tuple(s.keeper),
            tuple(s.keeper_v),
            intended,
            actual,
            z,
        )
        direction = np.array([c.length, actual]) - s.ball
        return (
            True,
            actual,
            np.zeros(2),
            self.scenario.shot_speed * direction / np.linalg.norm(direction),
        )


def _physical(s):
    """Detach native arrays and scalars for portable JSON and vector auto-reset."""
    return dict(
        attacker=s.attacker.tolist(),
        attacker_v=s.attacker_v.tolist(),
        keeper=s.keeper.tolist(),
        keeper_v=s.keeper_v.tolist(),
        ball=s.ball.tolist(),
        ball_v=s.ball_v.tolist(),
        shot=bool(s.shot),
        target_y=None if s.target_y is None else float(s.target_y),
        time=float(s.time),
        steps=int(s.steps),
        outcome=s.outcome,
    )


class _Assigned(gym.Wrapper):
    def __init__(self, env, version, assignment):
        super().__init__(env)
        self.version = version
        self._assignment = assignment
        self._ready = False

    def reset(self, *, seed=None, options=None):
        self._ready = False
        episode = self._assignment()
        if not isinstance(episode, Episode) or episode.version != self.version:
            raise ValueError("Assignment does not match the factory version")
        if options is not None and "scenario_id" in options:
            requested = options["scenario_id"]
            if (
                isinstance(requested, bool)
                or not isinstance(requested, (int, np.integer))
                or requested != episode.physical_id
            ):
                raise ValueError("Requested scenario_id differs from the assignment")

        native = self.env
        shot_key = episode.key("episode_shot")
        if self.version == "v2":
            native.episode = episode
            native.shot_key = shot_key
            native.release = native.trigger_ttc = native.shot_rng = None
            native.shot_draws = 0
        else:
            native.fixed_opponent = episode.opponent

        obs, info = native.reset(
            seed=seed, options={**(options or {}), "scenario_id": episode.physical_id}
        )
        scenario = {k: float(v) for k, v in vars(native.scenario).items()}
        self._reset_record = dict(
            episode=asdict(episode),
            scenario=scenario,
            steering=asdict(native.steering) if native.steering is not None else None,
            scenario_sha256=digest(canonical(scenario)),
            shot_key=shot_key,
            policy_key=episode.key("policy_action"),
        )
        self._rows = []
        self._release = None
        self._observed_flight = False
        self._ready = True
        return obs, {**info, "final_reset": deepcopy(self._reset_record)}

    def step(self, action):
        if not self._ready:
            raise gym.error.ResetNeeded("A successful assigned reset is required")
        native = self.env
        before = native.state
        possession = not before.shot
        incoming_obs = native._observation()
        obs, reward, term, trunc, info = native.step(action)
        after = native.state
        if possession and after.shot:
            self._release = self._release_record(before, after)
            info["release"] = deepcopy(self._release)
        if possession or term or trunc:
            row = dict(
                state=_physical(before),
                observation=incoming_obs.tolist(),
                submitted_action=np.asarray(action, dtype=np.float64).tolist(),
                next_state=_physical(after),
                next_observation=obs.tolist(),
                reward=float(reward),
                terminated=bool(term),
                truncated=bool(trunc),
                event_fraction=float(info["event_fraction"]) if term or trunc else None,
            )
            if possession:
                self._rows.append(row)
        if not possession:
            self._observed_flight = True
        if term or trunc:
            self._ready = False
            info["final_terminal"] = self._terminal(info, row)
        return obs, reward, term, trunc, info

    def _release_record(self, before, after):
        if self.version == "v1":
            release = Release(
                before.steps,
                before.time,
                tuple(before.ball),
                tuple(before.keeper),
                tuple(before.keeper_v),
                after.target_y,
                after.target_y,
                None,
            )
            ttc = None
        else:
            release = self.env.release
            ttc = self.env.trigger_ttc

        return dict(
            steps=int(release.steps),
            time=float(release.time),
            origin=list(map(float, release.origin)),
            keeper=list(map(float, release.keeper)),
            keeper_v=list(map(float, release.keeper_v)),
            intended_y=float(release.intended_y),
            realized_y=float(release.realized_y),
            z=None if release.z is None else float(release.z),
            reason="mandatory" if ttc is None else "pressure",
            trigger_ttc=None if ttc is None else float(ttc),
            depth=float(self.env.config.length - before.ball[0]),
            incoming_ball_v=before.ball_v.tolist(),
            velocity=after.ball_v.tolist(),
            shot_rng=self.env.shot_rng if self.version == "v2" else None,
        )

    def _terminal(self, info, row):
        release = self._release
        detail = {
            "interception": "pre_release_interception",
            "miss": "natural_miss",
        }.get(info["outcome"], info["outcome"])
        on_target = fixed = None
        if release is not None:
            on_target = bool(
                abs(release["realized_y"]) < self.env.config.goal_half_width
            )
            if detail == "save":
                detail = "on_target_save" if on_target else "off_target_contact"
            native_release = Release(
                **{k: release[k] for k in Release.__dataclass_fields__}
            )
            outcome, time, point = shot_fixed_exit(
                native_release, release["velocity"], self.env.config
            )
            fixed = dict(
                outcome=outcome, time=float(time), point=list(map(float, point))
            )

        raw = dict(
            reset=self._reset_record,
            rows=self._rows,
            release=release,
            shot_draws=self.env.shot_draws if self.version == "v2" else 0,
        )
        return dict(
            detail=detail,
            terminated=row["terminated"],
            truncated=row["truncated"],
            terminal_row=row,
            native_info={
                k: v.item() if isinstance(v, np.generic) else v
                for k, v in info.items()
                if k != "release"
            },
            state=row["next_state"],
            terminal_observation=row["next_observation"],
            observed_flight=self._observed_flight,
            on_target=on_target,
            shot_fixed=fixed,
            release=release,
            raw_prefix=raw,
            possession_prefix=digest(canonical(raw)),
        )


def make_env(version: Version, *, assignment: Callable[[], Episode]) -> gym.Env:
    """Factory for a private registered schedule; construction consumes no assignment."""
    if version not in ("v1", "v2") or not callable(assignment):
        raise ValueError("Expected a final environment version and assignment callback")
    native = FootballEnv() if version == "v1" else _BalancedRelease(opponent="adaptive")
    return _Assigned(native, version, assignment)
