"""R3a changes only the target supplied to the accepted release-time hook."""

import numpy as np
from .shot_accuracy_env import ShotAccuracyEnv


def targets(cfg):
    limit = min(cfg.target_y_limit, np.nextafter(cfg.goal_half_width, 0.0))
    return np.linspace(-limit, limit, 5)


def blind_target(cfg, sid, tag, probabilities):
    # Fresh tagged uniform, shared across blind arms and keepers on one ID.
    probs = np.asarray(probabilities, dtype=float)
    if probs.shape != (5,) or np.any(probs < 0) or not np.isclose(probs.sum(), 1):
        raise ValueError("Invalid five-target distribution")
    u = np.random.Generator(np.random.PCG64([sid, tag])).random()
    cdf = np.cumsum(probs)
    cdf[-1] = 1.0
    return float(targets(cfg)[np.searchsorted(cdf, u, side="right")])


class AimEnv(ShotAccuracyEnv):
    def __init__(self, cfg, rule, tag, probabilities=None):
        if rule not in ("direct", "adaptive", "matched", "uniform"):
            raise ValueError(rule)
        super().__init__(
            cfg,
            opponent="adaptive" if rule == "adaptive" else "direct",
            sigma_degrees=0,
        )
        self.rule, self.tag = rule, tag
        self.probabilities = probabilities if rule == "matched" else [0.2] * 5

    def _execution_target(self, state, intended_y):
        if self.rule in ("uniform", "matched"):
            intended_y = blind_target(
                self.config, self.scenario_id, self.tag, self.probabilities
            )
        return super()._execution_target(state, intended_y)
