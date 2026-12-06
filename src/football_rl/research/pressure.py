"""Pre-step, constant-velocity interception forecast for the reactive-release study."""

from ..geometry import DISTANCE_SQ_ATOL, contact_fraction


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
