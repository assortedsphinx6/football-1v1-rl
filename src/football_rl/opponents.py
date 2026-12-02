"""Seeded M2 opponents and disjoint scenario populations. SI units throughout."""

from dataclasses import dataclass
from math import cos, pi, sin

import numpy as np


# Half-open integer ranges. An ID is also the seed for its physical scenario.
BANKS = {
    "train": range(1_000_000, 901_000_000),
    "development": range(910_000_000, 910_000_100),
    "final_id": range(920_000_000, 920_001_000),
    "held_out": range(930_000_000, 930_000_500),
}
TRAIN_OPPONENTS = ("direct", "dribbling")


def bank_opponent(bank, scenario_id):
    population = BANKS[bank]
    if not population.start <= scenario_id < population.stop:
        raise ValueError(f"Scenario {scenario_id} is outside {bank}")
    if bank == "held_out":
        return "adaptive"
    return TRAIN_OPPONENTS[scenario_id % 2]


@dataclass(frozen=True)
class Steering:
    amplitude: float  # radians
    frequency: float  # cycles per second
    phase: float  # radians

    @classmethod
    def sample(cls, scenario_id):
        rng = np.random.default_rng(np.random.SeedSequence([scenario_id, 2102]))
        return cls(
            rng.uniform(0.35, 0.75), rng.uniform(0.45, 0.85), rng.uniform(0, 2 * pi)
        )

    def velocity(self, time, y, speed, half_width, dt):
        """Heading A sin(2π f t + φ). Limit lateral displacement at the touchline."""
        theta = self.amplitude * sin(2 * pi * self.frequency * time + self.phase)
        # Leave a 0.25 s approach margin so attaching the ball cannot cause a sideline exit.
        vy = np.clip(
            speed * sin(theta),
            (-half_width - y) / (dt + 0.25),
            (half_width - y) / (dt + 0.25),
        )
        return np.array([speed * cos(theta), vy])


def adaptive_target(ball, keeper, cfg, tie_draw):
    """Maximize keeper-to-shot-segment distance over five legal goal-plane aims.

    Ties within 1e-12 m² use the sign of the seeded scenario aim to select an
    extreme among tied candidates. The decision sees only pre-step positions.
    """
    limit = min(cfg.target_y_limit, np.nextafter(cfg.goal_half_width, 0.0))
    aims = np.linspace(-limit, limit, 5)
    segments = np.column_stack((np.full(5, cfg.length - ball[0]), aims - ball[1]))
    offset = keeper - ball
    fraction = np.clip((segments @ offset) / (segments**2).sum(axis=1), 0, 1)
    clearance_sq = ((offset - fraction[:, None] * segments) ** 2).sum(axis=1)
    tied = np.flatnonzero(clearance_sq >= clearance_sq.max() - 1e-12)
    return float(aims[tied[0] if tie_draw < 0 else tied[-1]])
