from dataclasses import replace

import numpy as np
import pytest
import torch
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from football_rl import FootballEnv, PitchConfig
from football_rl.behavior_diagnostics import profile
from football_rl.evaluation import greedy, stationary
from football_rl.opponents import BANKS


def test_stochastic_evaluation_is_reproducible_and_preserves_rng(monkeypatch):
    ids = BANKS["development"][:2]
    monkeypatch.setitem(BANKS, "development", ids)
    state = torch.random.get_rng_state().clone()

    def sampled(obs):
        return (2 * torch.rand(2) - 1).numpy()

    a = profile(PitchConfig(), sampled, 0.99, [], noise_seeds=[437])
    b = profile(PitchConfig(), sampled, 0.99, [], noise_seeds=[437])
    assert a == b and a["outcomes"]["episodes"] == 2
    assert torch.equal(torch.random.get_rng_state(), state)


def test_displacement_and_discount_use_physical_steps(monkeypatch):
    sid = BANKS["development"].start
    monkeypatch.setitem(BANKS, "development", range(sid, sid + 1))
    r = profile(PitchConfig(), stationary, 0.99, [sid])
    episode = r["traces"][str(sid)]
    steps = r["outcomes"]["steps"]
    assert len(episode["frames"]) == steps + 1
    assert r["pre"]["mean_toward_speed"] == r["pre"]["mean_speed"] == 0
    assert r["discounted_return"] == pytest.approx(
        (1 if episode["outcome"] == "save" else -1) * 0.99 ** (steps - 1)
    )


@pytest.mark.parametrize("horizon", [0.10, 8.0])
def test_vecenv_and_direct_evaluation_match_through_terminal(horizon):
    pitch = replace(PitchConfig(), horizon=horizon)
    raw = FootballEnv(pitch, bank="development")
    vec = DummyVecEnv([lambda: Monitor(FootballEnv(pitch, bank="development"))])
    opts = {"scenario_id": BANKS["development"].start}
    obs, _ = raw.reset(options=opts)
    vec.set_options(opts)
    np.testing.assert_array_equal(vec.reset()[0], obs)
    policy = greedy(pitch)
    while True:
        cmd = policy(obs)
        obs, reward, term, trunc, info = raw.step(cmd)
        wrapped, r, done, infos = vec.step(cmd[None, :])
        assert r[0] == reward and done[0] == (term or trunc)
        if done[0]:
            assert (
                trunc == (horizon == 0.10) and infos[0]["TimeLimit.truncated"] == trunc
            )
            np.testing.assert_array_equal(infos[0]["terminal_observation"], obs)
            assert (
                wrapped[0, -1] == 0
                and obs[-1] > 0
                and infos[0]["outcome"] == info["outcome"]
            )
            break
        np.testing.assert_array_equal(wrapped[0], obs)
    vec.close()
