"""Independent reconstruction from docs/REPLICATION_AUDIT.md (IIT Kanpur, c70199b)."""

from dataclasses import dataclass, replace
from math import pi, sin

import numpy as np


FORWARD = 1.52 / 90
KEEPER_X = 0.75
CONTACT_X = 3 / 128
CONTACT_Y = 35 / 192


@dataclass(frozen=True)
class ReferenceState:
    x: float = -0.75
    y: float = 0.0
    keeper_y: float = 0.0
    counter: int = 0
    streak: int = 0
    steps: int = 0

    @property
    def observation(self):
        return np.array(
            [self.x, self.y, KEEPER_X, self.keeper_y, self.counter, self.streak + 3],
            dtype=np.float32,
        )

    @property
    def outcome(self):
        if 0.77 - (self.x + 1 / 64) < 0.001:
            return "goal"
        if (
            abs(self.x - KEEPER_X) < CONTACT_X
            and abs(self.y - self.keeper_y) < CONTACT_Y
        ):
            return "save"
        return "ongoing"

    @property
    def reward(self):
        return {"ongoing": 0, "save": 1, "goal": -1}[self.outcome]


def _action(value):
    value = np.asarray(value)
    if value.shape not in ((), (1,)) or not np.isfinite(value).all():
        raise ValueError("Expected one finite scalar action")
    return float(np.clip(value.item(), -1, 1))


def advance(state, attacker_action, keeper_action):
    """Move both players using the old counter, then encode the next streak."""
    if state.outcome != "ongoing":
        raise ValueError("Start a new encounter after a terminal state")
    attacker, keeper = _action(attacker_action), _action(keeper_action)
    y = float(np.clip(state.y + FORWARD * attacker, -1, 1))
    gain = 2 * FORWARD / 3 * (1 + 0.85 * state.counter)
    keeper_y = float(np.clip(state.keeper_y + gain * keeper, -1, 1))
    sign = int(np.sign(keeper))
    if abs(keeper_y) == 1 or abs(keeper) < 0.8 or sign * state.streak < 0:
        streak = 0
    else:
        streak = sign * min(3, abs(state.streak) + 1)
    return replace(
        state,
        x=state.x + FORWARD,
        y=y,
        keeper_y=keeper_y,
        streak=streak,
        counter=state.counter + 1 if abs(streak) == 3 else 0,
        steps=state.steps + 1,
    )


@dataclass(frozen=True)
class SineAttacker:
    amplitude: float
    frequency: float

    @classmethod
    def sample(cls, rng):
        return cls(rng.uniform(0.8, 1.0), rng.uniform(-2.0, 2.0))

    def __call__(self, state):
        return self.amplitude * sin(pi * self.frequency * state.steps / 90)


def greedy_keeper(state):
    return float(np.sign(state.y - state.keeper_y))


def encounter(attacker, keeper):
    """Include reset and the first terminal state, using pre-step decisions."""
    states = [ReferenceState()]
    while states[-1].outcome == "ongoing":
        state = states[-1]
        states.append(advance(state, attacker(state), keeper(state)))
    return states
