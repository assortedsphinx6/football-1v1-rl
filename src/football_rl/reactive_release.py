"""Pre-step, constant-velocity interception forecast for the reactive-release study."""

from .geometry import DISTANCE_SQ_ATOL, contact_fraction
from .shot_accuracy_env import ShotAccuracyEnv


MAX_DEPTH = 14.0
LOOKAHEAD = 0.5


def pressure_ttc(state, config):
    """Seconds to first disc entry within the eligible half-second, else None."""
    if not 0 < config.length - state.ball[0] <= MAX_DEPTH:
        return None
    relative = state.ball - state.keeper
    velocity = state.ball_v - state.keeper_v
    if relative @ relative <= config.reach**2 + DISTANCE_SQ_ATOL:
        return None
    if relative @ velocity >= 0:
        return None
    fraction = contact_fraction(relative, LOOKAHEAD * velocity, config.reach)
    return None if fraction is None else LOOKAHEAD * fraction


class ReactiveReleaseEnv(ShotAccuracyEnv):
    """Use timing='reactive' to add pressure to the adaptive attacker's release rule."""

    def __init__(self, *args, timing="fixed", opponent="adaptive", **kwargs):
        if (
            timing not in ("fixed", "reactive")
            or opponent != "adaptive"
            or kwargs.get("bank") is not None
        ):
            raise ValueError(
                "Reactive release v1 requires a fixed or reactive adaptive opponent"
            )
        super().__init__(*args, opponent=opponent, **kwargs)
        self.timing = timing
        if timing == "reactive":
            self._early_release = self._under_pressure

    def reset(self, **kwargs):
        self.trigger_ttc = None
        self.incoming_ball_v = None
        return super().reset(**kwargs)

    def _under_pressure(self, state):
        self.trigger_ttc = pressure_ttc(state, self.config)
        return self.trigger_ttc is not None

    def _execution_target(self, state, intended_y):
        self.incoming_ball_v = tuple(state.ball_v)
        return super()._execution_target(state, intended_y)

    def terminal_record(self, info):
        row = super().terminal_record(info)
        reason = None
        depth = None
        if self.release:
            depth = self.config.length - self.release.origin[0]
            reason = "pressure" if self.trigger_ttc is not None else "mandatory"
        return dict(
            **row,
            timing=self.timing,
            release_reason=reason,
            release_depth=depth,
            trigger_ttc=self.trigger_ttc,
            incoming_ball_v=self.incoming_ball_v,
        )
