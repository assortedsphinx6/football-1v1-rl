"""Opt-in possession rules for the registered Reactive Feint v1 study."""

from dataclasses import dataclass
from math import cos, hypot, sin, sqrt

import numpy as np

from .evaluation import positioning_keeper


@dataclass(frozen=True)
class FeintConfig:
    heading_rad: float
    max_turn_rad_s: float
    max_attacker_accel_m_s2: float
    wall_limit_m: float
    max_distance_m: float
    min_closing_m_s: float
    bait_min_time_s: float
    cut_min_time_s: float
    max_contact_time_s: float
    min_inward_keeper_m_s: float
    min_bait_heading_rad: float
    min_lateral_keeper_m_s: float
    min_lateral_increment_m_s: float
    timed_age_steps: int
    expiry_age_steps: int
    bait_seed_tag: int


class FeintSteering:
    """Episode-local memory whose decisions see only pre-transition state."""

    def __init__(self, arm, scenario_id, scenario, pitch, config):
        if arm not in ("A1", "A2", "A3", "A4"):
            raise ValueError("Use the original direct path for A0")
        self.arm = arm
        self.scenario = scenario
        self.pitch = pitch
        self.config = config
        seed = np.random.SeedSequence([int(scenario_id), config.bait_seed_tag])
        rng = np.random.Generator(np.random.PCG64(seed))
        self.bait_sign = 2 * int(rng.integers(0, 2)) - 1
        self.mode = "approach"
        self.heading = 0.0
        self.target = 0.0
        self.bait_step = self.bait_time = self.bait_keeper_v = None
        self.switch_step = self.switch_time = self.cut_sign = None
        self.lock_reason = None

    def _eligible(self, ball, ball_v, keeper, keeper_v, time, *, reactive):
        c, p = self.config, self.pitch
        x_gap, y_gap = keeper[0] - ball[0], keeper[1] - ball[1]
        distance = hypot(x_gap, y_gap)
        if x_gap <= 0 or not p.reach < distance <= c.max_distance_m:
            return False
        closing = (
            x_gap * (ball_v[0] - keeper_v[0]) + y_gap * (ball_v[1] - keeper_v[1])
        ) / distance
        if closing <= 0 or closing < c.min_closing_m_s:
            return False
        floor = c.cut_min_time_s if reactive else c.bait_min_time_s
        speed = self.scenario.dribble_speed
        remaining = max(
            0,
            min(
                (p.length - ball[0] - self.scenario.release_distance) / speed,
                p.dribble_deadline - time,
            ),
        )
        wall = abs(ball[1]) + speed * sin(c.heading_rad) * (p.dribble_deadline - time)
        return (
            floor <= (distance - p.reach) / closing <= c.max_contact_time_s
            and remaining >= floor
            and wall <= c.wall_limit_m
            and (not reactive or -keeper_v[0] >= c.min_inward_keeper_m_s)
        )

    def _switch(self, step, time, direction):
        self.mode = "reverse"
        self.switch_step, self.switch_time = step, time
        self.cut_sign = direction
        self.target = direction * self.config.heading_rad

    def velocity(self, ball, ball_v, keeper, keeper_v, step, time, dt):
        c = self.config
        passed = keeper[0] <= ball[0]
        sign = self.bait_sign
        if self.mode == "approach":
            if passed:
                self.mode = "continue"
                self.lock_reason = "pass_before_onset"
            elif self.arm == "A3":
                if abs(keeper_v[1]) >= c.min_lateral_keeper_m_s and self._eligible(
                    ball, ball_v, keeper, keeper_v, time, reactive=True
                ):
                    self._switch(step, time, -1 if keeper_v[1] > 0 else 1)
            elif self._eligible(ball, ball_v, keeper, keeper_v, time, reactive=False):
                self.mode = "bait"
                self.bait_step, self.bait_time = step, time
                self.bait_keeper_v = tuple(keeper_v)
                self.target = sign * c.heading_rad
        elif self.mode == "bait":
            age = step - self.bait_step
            if self.arm == "A2" and age == c.timed_age_steps:
                self._switch(step, time, -sign)
            elif self.arm == "A4":
                if passed or age >= c.expiry_age_steps:
                    self.mode = "continue"
                    self.lock_reason = "pass_after_bait" if passed else "expired"
                elif (
                    age >= 1
                    and sign * self.heading >= c.min_bait_heading_rad
                    and sign * keeper_v[1] >= c.min_lateral_keeper_m_s
                    and sign * (keeper_v[1] - self.bait_keeper_v[1])
                    >= c.min_lateral_increment_m_s
                    and self._eligible(ball, ball_v, keeper, keeper_v, time, reactive=True)
                ):
                    self._switch(step, time, -sign)

        speed = self.scenario.dribble_speed
        max_turn = min(c.max_turn_rad_s, c.max_attacker_accel_m_s2 / speed) * dt
        change = self.target - self.heading
        self.heading = (
            self.target
            if abs(change) <= max_turn
            else self.heading + max(-max_turn, min(change, max_turn))
        )
        return speed * np.array([cos(self.heading), sin(self.heading)], dtype=np.float64)


def cautious_pursuit(config):
    """Limit the original Rush possession request and reuse its flight request."""
    rush = positioning_keeper(config, "rush")
    scale = np.array([config.length, config.half_width])
    lateral_cap = sqrt(2 * config.keeper_accel * config.reach)

    def act(obs):
        action = rush(obs)
        if obs[12]:
            return action
        distance = np.linalg.norm(obs[8:10] * scale - obs[4:6] * scale)
        request = action.astype(float) * config.keeper_speed
        requested_speed = np.linalg.norm(request)
        radial_cap = sqrt(2 * config.keeper_accel * max(distance - config.reach, 0))
        if requested_speed > radial_cap:
            request *= radial_cap / requested_speed
        request[1] = np.clip(request[1], -lateral_cap, lateral_cap)
        return (request / config.keeper_speed).astype(np.float32)

    return act
