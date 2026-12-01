"""Observation-only keepers and common-scenario evaluation."""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .env import FootballEnv, State


def stationary(obs):
    return np.zeros(2, dtype=np.float32)


def greedy(config):
    """Full-speed pursuit in metres. All policies use the same env actuator."""
    position_scales = np.array([config.length, config.half_width])

    def act(obs):
        delta = (obs[8:10] - obs[4:6]) * position_scales
        distance = np.linalg.norm(delta)
        return (delta / distance if distance else delta).astype(np.float32)

    return act


def random_keeper(policy_seed, scenario_id):
    rng = np.random.default_rng(np.random.SeedSequence([policy_seed, scenario_id]))
    return lambda obs: rng.uniform(-1, 1, size=2).astype(np.float32)


@dataclass
class Episode:
    info: dict
    states: list[State]


def rollout(env, policy, scenario_id, *, record=False):
    obs, _ = env.reset(options={"scenario_id": scenario_id})
    states = [env.state] if record else []
    while True:
        obs, _, terminated, truncated, info = env.step(policy(obs))
        if record:
            states.append(env.state)
        if terminated or truncated:
            return Episode(info, states)


def evaluate(config, scenario_ids, policy_factory, *, contact_enabled=True):
    """The factory creates fresh policy randomness per ID, independent of bank order."""
    env = FootballEnv(config, contact_enabled=contact_enabled)
    return [rollout(env, policy_factory(i), i).info for i in scenario_ids]


def summarize(records):
    counts = Counter(r["outcome"] for r in records)
    goals, saves, interceptions, misses, truncations = (
        counts[k] for k in ("goal", "save", "interception", "miss", "truncated")
    )
    resolved = goals + saves + interceptions + misses
    shots = [
        r for r in records if r["shot"] and r["outcome"] in ("save", "miss", "goal")
    ]
    return dict(
        episodes=len(records),
        goals=goals,
        saves=saves,
        interceptions=interceptions,
        misses=misses,
        truncations=truncations,
        steps=sum(r["steps"] for r in records),
        prevention=(saves + interceptions + misses) / resolved if resolved else None,
        conditional_save=saves / len(shots) if shots else None,
        mean_resolved_return=(
            (saves + interceptions + misses - goals) / resolved if resolved else None
        ),
    )
