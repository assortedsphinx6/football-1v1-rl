"""Research-only environment and private terminal trace for shot-accuracy-v1."""

from dataclasses import asdict

from .env import FootballEnv
from .shot_accuracy import (
    Release,
    SCALES_DEG,
    noisy_target,
    shot_fixed_exit,
    standardized_draw,
)


class ShotAccuracyEnv(FootballEnv):
    def __init__(self, *args, sigma_degrees=0, **kwargs):
        if sigma_degrees not in SCALES_DEG:
            raise ValueError(f"sigma_degrees must be one of {SCALES_DEG}")
        super().__init__(*args, **kwargs)
        self.sigma_degrees = sigma_degrees
        self.release = None

    def reset(self, *, seed=None, options=None):
        self.release = None
        return super().reset(seed=seed, options=options)

    def _execution_target(self, state, intended_y):
        realized_y, z = intended_y, None
        if self.sigma_degrees:
            z = standardized_draw(self.scenario_id)
            realized_y = noisy_target(
                state.ball, self.config.length, intended_y, self.sigma_degrees, z
            )
        self.release = Release(
            state.steps,
            state.time,
            tuple(state.ball),
            tuple(state.keeper),
            tuple(state.keeper_v),
            intended_y,
            realized_y,
            z,
        )
        # State.target_y is the exact endpoint expected by the frozen crossing code.
        return realized_y

    def terminal_record(self, info):
        """Call after step returns terminal info. This trace never enters policy input."""
        s = self.state
        if (
            s is None
            or s.outcome == "ongoing"
            or info != self._info(info["event_fraction"])
        ):
            raise ValueError("Expected this encounter's terminal info")
        release = self.release
        detail = {
            "interception": "pre_release_interception",
            "miss": "natural_miss",
        }.get(s.outcome, s.outcome)
        on_target, fixed, velocity = None, None, None
        if release is not None:
            on_target = bool(abs(release.realized_y) < self.config.goal_half_width)
            velocity = tuple(s.ball_v)
            outcome, time, point = shot_fixed_exit(release, s.ball_v, self.config)
            fixed = dict(outcome=outcome, time=time, point=point)
            if s.outcome == "save":
                detail = "on_target_save" if on_target else "off_target_contact"
        return dict(
            **info,
            sigma_degrees=self.sigma_degrees,
            detail=detail,
            on_target=on_target,
            release=asdict(release) if release else None,
            velocity=velocity,
            shot_fixed=fixed,
        )
