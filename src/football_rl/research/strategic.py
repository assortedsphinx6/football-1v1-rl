"""R3 wave-two scientific choices on the unchanged R7 motion and event kernel."""

from dataclasses import dataclass
import numpy as np
from .variants import ResearchEnv, Variant, FEINT_CONFIG
from .feint import FeintSteering
from .pressure import pressure_ttc
from .shot import Release, noisy_target
from .strategic_forecast import forecast, z_quantile
from ..opponents import adaptive_target

IDENTITY = "r3-strategic-environment-v2"


@dataclass(frozen=True)
class Strategy:
    aim: str = "actual"
    timing: str = "fixed"
    steering: str = "A0"
    noise: int = 0

    def __post_init__(self):
        if (
            self.aim not in ("actual", "nominal", "risk", "direct")
            or self.timing not in ("fixed", "reactive")
            or self.steering not in ("A0", "A2", "A4")
            or self.noise not in (0, 4)
            or (self.aim == "risk" and self.noise != 4)
        ):
            raise ValueError("Unknown strategic configuration")


def aim_grid(c):
    limit = min(c.target_y_limit, np.nextafter(c.goal_half_width, 0.0))
    return np.linspace(-limit, limit, 5)


class StrategicEnv(ResearchEnv):
    def __init__(self, strategy, ids, draw_index=0, noise_tag=None, **kwargs):
        self.strategy = strategy
        self.draw_index = draw_index
        self.noise_tag = noise_tag
        if strategy.noise and (noise_tag is None or not 0 <= draw_index < 8):
            raise ValueError("Nested noise requires an allocated tag and draw index")
        opponent = "direct" if strategy.aim == "direct" else "adaptive"
        super().__init__(Variant("baseline-v1", opponent), ids, **kwargs)
        self.sigma_degrees = strategy.noise

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.forecasts = None
        if self.strategy.steering != "A0":
            self.feint = FeintSteering(
                self.strategy.steering,
                self.scenario_id,
                self.scenario,
                self.config,
                FEINT_CONFIG,
            )
        return obs, info

    def _choose(self, s):
        c = self.config
        tie = self.scenario.target_y
        if self.strategy.aim == "direct":
            return tie
        if self.strategy.noise:
            grid = aim_grid(c)
            self.forecasts = forecast(s.ball, s.keeper, s.keeper_v, s.time, c, grid)
            if self.strategy.aim == "risk":
                scores = self.forecasts[:, 0]
                tied = np.flatnonzero(scores >= scores.max() - 1e-12)
                return float(grid[tied[0 if tie < 0 else -1]])
        keeper = (
            np.asarray(c.keeper_start) if self.strategy.aim == "nominal" else s.keeper
        )
        return adaptive_target(s.ball, keeper, c, tie)

    def _possession(self, s, dt):
        c = self.config
        mandatory = (
            c.length - s.ball[0] <= self.scenario.release_distance
            or s.time >= c.dribble_deadline
        )
        if not mandatory and self.strategy.timing == "reactive":
            self.trigger_ttc = pressure_ttc(s, c)
        if mandatory or self.trigger_ttc is not None:
            intended = self._choose(s)
            actual, z = intended, None
            if self.sigma_degrees:
                u = np.random.default_rng(
                    [self.scenario_id, self.noise_tag + self.draw_index]
                ).random()
                z = z_quantile(u)
                actual = noisy_target(s.ball, c.length, intended, self.sigma_degrees, z)
            self.incoming_ball_v = tuple(s.ball_v)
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
        if self.feint is None:
            return False, s.target_y, s.attacker_v, s.ball_v
        v = self.feint.velocity(
            tuple(s.ball),
            tuple(s.ball_v),
            tuple(s.keeper),
            tuple(s.keeper_v),
            s.steps,
            s.time,
            dt,
        )
        return False, s.target_y, v, v

    def terminal_record(self, info):
        row = super().terminal_record(info)
        f = self.feint
        row.update(
            timing=self.strategy.timing,
            release_reason=(
                ("pressure" if self.trigger_ttc is not None else "mandatory")
                if self.release
                else None
            ),
            incoming_ball_v=self.incoming_ball_v,
            trigger_ttc=self.trigger_ttc,
            forecast=self.forecasts.tolist() if self.forecasts is not None else None,
            bait_step=f.bait_step if f else None,
            switch_step=f.switch_step if f else None,
            steering_mode=f.mode if f else None,
            steering_lock=f.lock_reason if f else None,
        )
        return row
