"""Provisional SI-unit defaults from PROJECT_SCOPE.md §4.1."""

from dataclasses import astuple, dataclass
from math import isfinite


@dataclass(frozen=True)
class PitchConfig:
    length: float = 25.0
    half_width: float = 12.0
    goal_half_width: float = 3.66
    dt: float = 0.05
    start_distance: tuple = (14.0, 20.0)
    start_y_limit: float = 5.0
    keeper_start: tuple = (23.5, 0.0)
    keeper_x_bounds: tuple = (13.0, 24.5)
    dribble_speed: tuple = (3.0, 6.0)
    keeper_speed: float = 4.5
    keeper_accel: float = 8.0
    reach: float = 0.7
    shot_speed: tuple = (15.0, 25.0)
    release_distance: tuple = (8.0, 12.0)
    target_y_limit: float = 3.4
    dribble_deadline: float = 5.0
    horizon: float = 8.0

    def __post_init__(self):
        for field in astuple(self):
            values = field if isinstance(field, (list, tuple)) else (field,)
            if not all(isfinite(v) for v in values):
                raise ValueError("Configuration values must be finite")
        if (
            min(
                self.length,
                self.half_width,
                self.dt,
                self.keeper_speed,
                self.keeper_accel,
                self.reach,
                self.dribble_deadline,
                self.horizon,
            )
            <= 0
        ):
            raise ValueError("Physical scales and time limits must be positive")
        if not 0 < self.goal_half_width <= self.half_width:
            raise ValueError("Goal must fit inside the pitch")
        if not 0 <= self.start_y_limit <= self.half_width or self.target_y_limit < 0:
            raise ValueError("Invalid lateral sampling limits")
        for low, high in (
            self.start_distance,
            self.release_distance,
            self.dribble_speed,
            self.shot_speed,
        ):
            if not 0 < low <= high:
                raise ValueError(
                    "Distance and speed ranges must be positive and ordered"
                )
        if max(self.start_distance[1], self.release_distance[1]) > self.length:
            raise ValueError("Encounter distances must fit on the pitch")
        if self.dt * self.dribble_speed[1] >= self.release_distance[0]:
            raise ValueError(
                "A single dribble step could overrun the goal before release"
            )
        left, right = self.keeper_x_bounds
        x, y = self.keeper_start
        if not (
            0 <= left < right <= self.length
            and left <= x <= right
            and abs(y) <= self.half_width
        ):
            raise ValueError("Invalid keeper bounds or starting position")
