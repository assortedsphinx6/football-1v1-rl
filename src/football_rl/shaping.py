"""Optional training reward for the matched M2 sandbox (Ng, Harada & Russell, 1999)."""

import gymnasium as gym
import numpy as np

from .env import FootballEnv


def distance_potential(state):
    """Physical ball/keeper coordinates in metres. The denominator is fixed at 25 m."""
    return -min(float(np.linalg.norm(state.ball - state.keeper)) / 25.0, 1.0)


class PotentialReward(gym.Wrapper):
    """Wrap the raw training simulator, inside SB3's Monitor and auto-reset VecEnv."""

    gamma = 0.99

    def __init__(self, env):
        if not isinstance(env, FootballEnv) or env.bank != "train":
            raise ValueError("PotentialReward requires a raw training-bank FootballEnv")
        super().__init__(env)
        self._phi = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._phi = distance_potential(self.env.state)
        return obs, info

    def step(self, action):
        obs, base, terminated, truncated, info = self.env.step(action)
        # The simulator still holds this encounter's final physical state on timeout.
        next_phi = 0.0 if terminated else distance_potential(self.env.state)
        shaped = base + self.gamma * next_phi - self._phi
        info.update(shaped_reward=shaped, phi_current=self._phi, phi_next=next_phi)
        self._phi = next_phi
        return obs, shaped, terminated, truncated, info
