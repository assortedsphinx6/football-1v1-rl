"""Keeper-only Gymnasium interface to the shared ground-shot encounter."""

from dataclasses import dataclass, replace

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .config import PitchConfig
from .opponents import BANKS, TRAIN_OPPONENTS, Steering, adaptive_target, bank_opponent
from .geometry import DISTANCE_SQ_ATOL, contact_fraction, field_crossing, first_event


@dataclass(frozen=True)
class Scenario:
    start_x: float
    start_y: float
    dribble_speed: float
    shot_speed: float
    release_distance: float
    target_y: float

    @classmethod
    def from_id(cls, scenario_id, cfg):
        rng = np.random.default_rng(scenario_id)
        return cls(
            cfg.length - rng.uniform(*cfg.start_distance),
            rng.uniform(-cfg.start_y_limit, cfg.start_y_limit),
            rng.uniform(*cfg.dribble_speed),
            rng.uniform(*cfg.shot_speed),
            rng.uniform(*cfg.release_distance),
            rng.uniform(-cfg.target_y_limit, cfg.target_y_limit),
        )


@dataclass(frozen=True)
class State:
    attacker: np.ndarray
    attacker_v: np.ndarray
    keeper: np.ndarray
    keeper_v: np.ndarray
    ball: np.ndarray
    ball_v: np.ndarray
    shot: bool = False
    time: float = 0.0
    steps: int = 0
    outcome: str = "ongoing"
    target_y: float | None = None


REWARDS = {
    "ongoing": 0.0,
    "goal": -1.0,
    "interception": 1.0,
    "save": 1.0,
    "miss": 1.0,
    "truncated": 0.0,
}


def bounded_action(action):
    raw = np.asarray(action)
    if raw.shape != (2,) or raw.dtype.kind not in "fiu" or not np.isfinite(raw).all():
        raise ValueError("Keeper action must contain two finite real numbers")
    clipped = np.clip(raw.astype(np.float64), -1.0, 1.0)
    return clipped / max(1.0, np.linalg.norm(clipped))


def keeper_motion(state, action, cfg, dt):
    """Cap free acceleration first. Wall reaction may remove outward velocity instantly."""
    return project_motion(state.keeper, state.keeper_v, action, cfg, dt)


def project_motion(position, velocity, action, cfg, dt):
    """Advance one keeper, or a batch of candidate keeper paths for forecasting."""
    change = cfg.keeper_speed * action - velocity
    norm = (
        np.linalg.norm(change)
        if change.ndim == 1
        else np.linalg.norm(change, axis=-1, keepdims=True)
    )
    velocity = velocity + change / np.maximum(1.0, norm / (cfg.keeper_accel * dt))
    lower = np.array([cfg.keeper_x_bounds[0], -cfg.half_width])
    upper = np.array([cfg.keeper_x_bounds[1], cfg.half_width])
    end = np.clip(position + dt * velocity, lower, upper)
    blocked = ((end <= lower) & (velocity < 0)) | ((end >= upper) & (velocity > 0))
    return end, np.where(blocked, 0.0, velocity)


class FootballEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        config=None,
        render_mode=None,
        contact_enabled=True,
        *,
        opponent=None,
        bank=None,
        possession_steering_factory=None,
    ):
        """Use a named bank or a fixed opponent, with optional direct possession steering."""
        super().__init__()
        self.config = c = config if config is not None else PitchConfig()
        if render_mode not in (None, "rgb_array"):
            raise ValueError("Supported render mode is rgb_array")
        self.render_mode = render_mode
        self.metadata = dict(self.metadata, render_fps=max(1, round(1 / c.dt)))
        if bank is not None and (bank not in BANKS or opponent is not None):
            raise ValueError("A named bank determines its own opponents")
        if opponent is not None and opponent not in (*TRAIN_OPPONENTS, "adaptive"):
            raise ValueError(f"Unknown opponent: {opponent}")
        self.bank = bank
        self.fixed_opponent = opponent or "direct"
        if possession_steering_factory is not None and (
            bank is not None or self.fixed_opponent != "direct"
        ):
            raise ValueError("Custom possession steering requires fixed direct and no bank")
        self.possession_steering_factory = possession_steering_factory
        self.possession_steering = None
        self.contact_enabled = contact_enabled
        self.action_space = spaces.Box(-1, 1, shape=(2,), dtype=np.float32)
        self.scales = np.array(
            [
                c.length,
                c.half_width,
                *([c.dribble_speed[1]] * 2),
                c.length,
                c.half_width,
                *([c.keeper_speed] * 2),
                c.length,
                c.half_width,
                *([max(c.shot_speed[1], c.dribble_speed[1])] * 2),
                1,
                c.horizon,
            ]
        )
        lower = np.array([0, -1, -1, -1] * 3 + [0, 0], dtype=np.float32)
        self.observation_space = spaces.Box(lower, np.ones(14, dtype=np.float32))
        self.state = None

    def _observation(self):
        s = self.state
        values = np.r_[
            s.attacker,
            s.attacker_v,
            s.keeper,
            s.keeper_v,
            s.ball,
            s.ball_v,
            s.shot,
            s.time,
        ]
        return (values / self.scales).astype(np.float32)

    def _info(self, fraction=None):
        s = self.state
        info = dict(
            scenario_id=self.scenario_id,
            opponent_id=self.opponent_id,
            steps=s.steps,
            outcome=s.outcome,
            base_reward=REWARDS[s.outcome],
            shot=s.shot,
            time=s.time,
        )
        if self.bank is not None:
            info["bank"] = self.bank
        if s.outcome != "ongoing":
            info.update(
                event_fraction=fraction,
                ball_x=float(s.ball[0]),
                ball_y=float(s.ball[1]),
                keeper_distance=float(np.linalg.norm(s.ball - s.keeper)),
            )
        return info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        scenario_id = (options or {}).get("scenario_id")
        if scenario_id is None:
            if self.possession_steering_factory is not None:
                raise ValueError("Custom possession steering requires an explicit scenario_id")
            population = BANKS[self.bank] if self.bank else range(0, 2**63 - 1)
            scenario_id = self.np_random.integers(population.start, population.stop)
        if not isinstance(scenario_id, (int, np.integer)) or scenario_id < 0:
            raise ValueError("scenario_id must be a nonnegative integer")
        self.opponent_id = (
            bank_opponent(self.bank, scenario_id) if self.bank else self.fixed_opponent
        )
        self.scenario_id = int(scenario_id)
        self.steering = (
            Steering.sample(self.scenario_id)
            if self.opponent_id == "dribbling"
            else None
        )
        self.scenario = p = Scenario.from_id(self.scenario_id, self.config)
        if self.possession_steering_factory is not None:
            self.possession_steering = self.possession_steering_factory(
                self.scenario_id, p
            )
        attacker = np.array([p.start_x, p.start_y])
        velocity = np.array([p.dribble_speed, 0.0])
        if self.steering:
            velocity = self.steering.velocity(
                0, p.start_y, p.dribble_speed, self.config.half_width, self.config.dt
            )
        self.state = State(
            attacker,
            velocity,
            np.array(self.config.keeper_start, dtype=float),
            np.zeros(2),
            attacker.copy(),
            velocity.copy(),
        )
        return self._observation(), self._info()

    def step(self, action):
        s, c = self.state, self.config
        if s is None or s.outcome != "ongoing":
            raise gym.error.ResetNeeded("Call reset before stepping a new encounter")
        action = bounded_action(action)
        relative = s.ball - s.keeper
        if (
            self.contact_enabled
            and relative @ relative <= c.reach**2 + DISTANCE_SQ_ATOL
        ):
            u = 0.0
            self.state = replace(
                s, steps=s.steps + 1, outcome="save" if s.shot else "interception"
            )
        else:
            # Integer frame times avoid an extra step at the deadline or horizon.
            next_time = min((s.steps + 1) * c.dt, c.horizon)
            dt = next_time - s.time
            keeper_end, keeper_v = keeper_motion(s, action, c, dt)
            ready = c.length - s.ball[0] <= self.scenario.release_distance
            shot = bool(s.shot or ready or s.time >= c.dribble_deadline)
            target_y = s.target_y
            attacker_v = np.zeros(2) if shot else s.attacker_v
            ball_v = s.ball_v
            if not shot and self.steering:
                attacker_v = self.steering.velocity(
                    s.time, s.ball[1], self.scenario.dribble_speed, c.half_width, dt
                )
                ball_v = attacker_v
            elif not shot and self.possession_steering is not None:
                attacker_v = self.possession_steering.velocity(
                    tuple(s.ball),
                    tuple(s.ball_v),
                    tuple(s.keeper),
                    tuple(s.keeper_v),
                    s.steps,
                    s.time,
                    dt,
                )
                ball_v = attacker_v
            if shot and not s.shot:
                target_y = self.scenario.target_y
                if self.opponent_id == "adaptive":
                    target_y = adaptive_target(s.ball, s.keeper, c, target_y)
                direction = np.array([c.length, target_y]) - s.ball
                ball_v = (
                    self.scenario.shot_speed * direction / np.linalg.norm(direction)
                )
            ball_delta = dt * ball_v
            keeper_delta = keeper_end - s.keeper
            contact = (
                contact_fraction(relative, ball_delta - keeper_delta, c.reach)
                if self.contact_enabled
                else None
            )
            crossing = field_crossing(s.ball, ball_delta, c, target_y)
            u, outcome = first_event(contact, crossing, shot)
            ball = (
                crossing[2] if outcome in ("goal", "miss") else s.ball + u * ball_delta
            )
            if outcome == "ongoing" and next_time >= c.horizon:
                outcome = "truncated"
            time = next_time if u == 1 else s.time + u * dt
            # Interior terminal snapshots use the velocity of the projected linear path.
            attacker = s.attacker if shot else ball.copy()
            self.state = State(
                attacker,
                attacker_v,
                s.keeper + u * keeper_delta,
                keeper_v if u == 1 else keeper_delta / dt,
                ball,
                ball_v,
                shot,
                time,
                s.steps + 1,
                outcome,
                target_y,
            )
        info = self._info(u)
        outcome = self.state.outcome
        return (
            self._observation(),
            info["base_reward"],
            outcome not in ("ongoing", "truncated"),
            outcome == "truncated",
            info,
        )

    def render(self):
        if self.render_mode == "rgb_array":
            if self.state is None:
                raise gym.error.ResetNeeded("Call reset before rendering")
            from .render import rgb_frame

            return rgb_frame(self.config, [self.state])
