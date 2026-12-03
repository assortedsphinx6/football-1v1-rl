"""Training-only IITK-inspired terminal distance in normalized pitch coordinates."""

import math
import gymnasium as gym

from .env import FootballEnv


def terminal_distance(ball, keeper):
    return (
        2 * abs(float(ball[0] - keeper[0])) / 25 + abs(float(ball[1] - keeper[1])) / 12
    )


def distance_reward(d):
    return 2 * math.exp(-3 * d**2) - 1


class TerminalDistanceReward(gym.Wrapper):
    def __init__(self, env):
        if not isinstance(env, FootballEnv) or env.bank != "train":
            raise ValueError("Requires a raw training-bank simulator")
        super().__init__(env)

    def step(self, action):
        obs, _, term, trunc, info = self.env.step(action)
        state = self.env.state
        d = terminal_distance(state.ball, state.keeper) if term or trunc else None
        reward = distance_reward(d) if term else 0.0
        info.update(terminal_distance=d, training_reward=reward)
        return obs, reward, term, trunc, info
