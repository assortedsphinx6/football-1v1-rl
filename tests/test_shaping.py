from dataclasses import replace
from types import SimpleNamespace

from gymnasium.utils.env_checker import check_env as gym_check
import numpy as np
import pytest
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.env_checker import check_env as sb3_check

from football_rl import FootballEnv, PitchConfig
from football_rl.diagnostic_runs import BufferAudit
from football_rl.evaluation import greedy, stationary
from football_rl.opponents import BANKS
from football_rl.shaping import PotentialReward, distance_potential


def test_potential_in_metres_and_cap():
    for offset, expected in (
        ([0, 0], 0),
        ([3, 4], -0.2),
        ([25, 0], -1),
        ([24, 18], -1),
    ):
        assert (
            distance_potential(
                SimpleNamespace(ball=np.array(offset), keeper=np.zeros(2))
            )
            == expected
        )
    with pytest.raises(ValueError):
        PotentialReward(FootballEnv(bank="development"))


@pytest.mark.parametrize("horizon", [8.0, 0.1])
def test_dynamics_reset_and_telescoping(horizon):
    cfg = replace(PitchConfig(), horizon=horizon)
    raw = FootballEnv(cfg, bank="train")
    wrapped = PotentialReward(FootballEnv(cfg, bank="train"))
    for i in range(12):
        opts = {"scenario_id": BANKS["train"].start + i}
        obs, info = raw.reset(seed=91, options=opts)
        other, other_info = wrapped.reset(seed=91, options=opts)
        np.testing.assert_array_equal(obs, other)
        assert info == other_info
        first = distance_potential(raw.state)
        base_sum = shaped_sum = 0.0
        policy = greedy(cfg) if i % 3 else stationary
        while True:
            current = distance_potential(raw.state)
            action = policy(obs)
            obs, base, term, trunc, info = raw.step(action)
            other, shaped, t2, u2, diag = wrapped.step(action)
            np.testing.assert_array_equal(obs, other)
            for field in vars(raw.state):
                np.testing.assert_equal(
                    getattr(raw.state, field), getattr(wrapped.env.state, field)
                )
            assert (term, trunc) == (t2, u2) and dict(
                (k, diag[k]) for k in info
            ) == info
            nxt = 0 if term else distance_potential(raw.state)
            assert diag["phi_current"] == current and diag["phi_next"] == nxt
            assert shaped == diag["shaped_reward"] == base + 0.99 * nxt - current
            discount = 0.99 ** (info["steps"] - 1)
            base_sum += discount * base
            shaped_sum += discount * shaped
            if term or trunc:
                assert trunc == (horizon == 0.1)
                if trunc:
                    assert nxt < 0
                assert shaped_sum == pytest.approx(
                    base_sum - first + 0.99 ** info["steps"] * nxt, abs=1e-12
                )
                break


def test_shaping_checkers():
    w = PotentialReward(FootballEnv(bank="train"))
    gym_check(w, skip_render_check=True, skip_close_check=True)
    sb3_check(w, warn=True)


@pytest.mark.parametrize("alg", [PPO, SAC])
def test_actual_timeout_buffers_use_final_observation(alg, monkeypatch):
    cfg = replace(PitchConfig(), horizon=0.1)
    w = PotentialReward(FootballEnv(cfg, bank="train"))
    audit = BufferAudit(shaped=True)
    args = dict(seed=23, device="cpu", learning_rate=0, policy_kwargs={"net_arch": [8]})
    if alg is PPO:
        model = alg("MlpPolicy", w, n_steps=16, n_epochs=1, batch_size=8, **args)
        # This fixture assigns value 1.75 at timeout and zero at reset.
        monkeypatch.setattr(
            model.policy, "predict_values", lambda obs: 1.75 * obs[:, -1:]
        )
    else:
        model = alg("MlpPolicy", w, buffer_size=32, learning_starts=32, **args)
    model.learn(16, callback=audit)
    assert audit.intervals[0]["timeouts"] == 8
    buf = model.rollout_buffer if alg is PPO else model.replay_buffer

    # Every second transition is a timeout; derive phi independently from both stored
    # observations. The reset has time zero, the truncated final observation has time one.
    def phi(obs):
        return -min(
            1, np.linalg.norm((obs[8:10].astype(float) - obs[4:6]) * [25, 12]) / 25
        )

    if alg is SAC:
        idx = np.arange(1, 16, 2)
        assert np.all(buf.dones[idx, 0]) and np.all(buf.timeouts[idx, 0])
        assert np.all(buf.next_observations[idx, 0, -1] == 1)
        assert np.all(buf._get_samples(idx).dones.cpu().numpy() == 0)
        for i in idx:
            assert buf.rewards[i, 0] == pytest.approx(
                0.99 * phi(buf.next_observations[i, 0]) - phi(buf.observations[i, 0]),
                abs=2e-7,
            )
    else:
        # BufferAudit independently checked every reward including the timeout value.
        assert np.all(buf.rewards[1::2, 0] > 1.6)
    model.get_env().close()


@pytest.mark.parametrize("alg", [PPO, SAC])
def test_actual_buffers_at_genuine_terminals(alg):
    w = PotentialReward(FootballEnv(bank="train"))
    args = dict(seed=23, device="cpu", policy_kwargs={"net_arch": [8]})
    audit = BufferAudit(shaped=True)
    if alg is PPO:
        model = alg("MlpPolicy", w, n_steps=128, n_epochs=1, batch_size=32, **args)
    else:
        model = alg("MlpPolicy", w, buffer_size=256, learning_starts=256, **args)
    model.learn(128, callback=audit)
    assert audit.intervals[0]["timeouts"] == 0
    assert audit.intervals[0]["terminals"] >= 1
    assert all(abs(ep["base_reward"]) == 1 for ep in audit.episodes)
    model.get_env().close()
