"""Independent football goalkeeper simulations for The Art of the Finish."""

from gymnasium.envs.registration import register

from .config import PitchConfig
from .env import FootballEnv

register(id="Football1v1-v0", entry_point="football_rl.env:FootballEnv")
