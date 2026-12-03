from dataclasses import replace
import math

import numpy as np
import pytest
import torch
from torch.distributions import Normal, TanhTransform, TransformedDistribution
from stable_baselines3 import PPO, SAC

from football_rl import FootballEnv, PitchConfig
from football_rl.action_sandbox import ActionAudit
from football_rl.env import bounded_action
from football_rl.evaluation import greedy, stationary
from football_rl.opponents import BANKS
from football_rl.ppo_actions import (
    BoundedMeanPolicy,
    TransformedPolicy,
    TransformedPPO,
    TanhNormal,
)
from football_rl.terminal_reward import (
    TerminalDistanceReward,
    terminal_distance,
    distance_reward,
)


def test_transformed_density_entropy_and_gradients():
    mu = torch.tensor([[0.7, -1.2]], dtype=torch.float64, requires_grad=True)
    logs = torch.tensor([-0.3, 0.2], dtype=torch.float64, requires_grad=True)
    d = TanhNormal(2).proba_distribution(mu, logs)
    u = torch.tensor([[0.2, -5.3], [3.0, -1.7]], dtype=torch.float64)
    ref = TransformedDistribution(Normal(mu, logs.exp()), [TanhTransform()])
    torch.testing.assert_close(d.latent_log_prob(u), ref.log_prob(u.tanh()).sum(-1))
    torch.testing.assert_close(d.log_prob(u.tanh()), d.latent_log_prob(u))
    tail = torch.tensor([[32.0, -40.0]], dtype=torch.float64)
    assert (
        torch.isfinite(d.latent_log_prob(tail)).all()
        and torch.isfinite(d.log_prob(tail.tanh())).all()
    )
    # Independent numerical integral of transformed entropy on a fine normal grid.
    z = torch.linspace(-9, 9, 3001, dtype=mu.dtype).unsqueeze(-1)
    a = mu + logs.exp() * z
    log_jac = -2 * torch.log(torch.cosh(a))
    correction = torch.trapezoid(
        log_jac * torch.exp(-z * z / 2) / math.sqrt(2 * math.pi), z[:, 0], dim=0
    ).sum()
    torch.testing.assert_close(
        d.entropy().squeeze(),
        d.distribution.entropy().sum() + correction,
        atol=3e-6,
        rtol=0,
    )
    (-d.latent_log_prob(u).mean() - 0.01 * d.entropy().mean()).backward()
    assert torch.isfinite(mu.grad).all() and torch.isfinite(logs.grad).all()


@pytest.mark.parametrize("kind", ["a0", "a1", "a2", "sac"])
@pytest.mark.parametrize("timeout", [False, True])
def test_training_buffers_and_reloaded_inference(kind, timeout, tmp_path):
    cfg = replace(PitchConfig(), horizon=0.1 if timeout else 8.0)
    env = TerminalDistanceReward(FootballEnv(cfg, bank="train"))
    mode = {
        "a0": "MlpPolicy",
        "a1": BoundedMeanPolicy,
        "a2": TransformedPolicy,
        "sac": "MlpPolicy",
    }[kind]
    algo = {"a0": PPO, "a1": PPO, "a2": TransformedPPO, "sac": SAC}[kind]
    kwargs = (
        dict(n_steps=128, batch_size=32, n_epochs=2)
        if kind != "sac"
        else dict(buffer_size=256, learning_starts=32, batch_size=16)
    )
    m = algo(
        mode, env, seed=17, device="cpu", policy_kwargs={"net_arch": [16, 16]}, **kwargs
    )
    before = [p.detach().clone() for p in m.policy.parameters()]
    audit = ActionAudit(True)
    m.learn(256, callback=audit)
    assert any(not torch.equal(a, b) for a, b in zip(before, m.policy.parameters()))
    assert all(torch.isfinite(p).all() for p in m.policy.parameters())
    assert audit.intervals[0]["terminals"] >= 1
    assert (audit.intervals[0]["timeouts"] > 0) == timeout
    if kind != "sac":
        assert audit.intervals[0]["max_preupdate_ratio_error"] < 1e-5
        assert not m.use_sde
    obs, _ = env.reset(seed=3)
    if kind in ("a1", "a2"):
        x = m.policy.obs_to_tensor(obs)[0]
        latent = m.policy.mlp_extractor.forward_actor(m.policy.extract_features(x))
        expected = m.policy.action_net(latent).tanh().detach().numpy()[0]
        np.testing.assert_allclose(m.predict(obs, deterministic=True)[0], expected)
    path = tmp_path / "model"
    m.save(path)
    other = algo.load(path, env=env)
    for deterministic in (True, False):
        torch.manual_seed(7)
        a = m.predict(obs, deterministic=deterministic)[0]
        torch.manual_seed(7)
        b = other.predict(obs, deterministic=deterministic)[0]
        np.testing.assert_array_equal(a, b)
        assert env.action_space.contains(a)
        np.testing.assert_allclose(
            bounded_action(a), a / max(1, np.linalg.norm(a)), atol=1e-7
        )
    if kind == "a2":
        other.learn(128, callback=ActionAudit(True))
    m.get_env().close()


def test_terminal_geometry_and_zero_nonterminal_reward():
    assert terminal_distance(
        np.array([12.0, -3.0]), np.array([9.0, 3.0])
    ) == pytest.approx(0.74)
    assert distance_reward(0.74) == pytest.approx(2 * math.exp(-3 * 0.74**2) - 1)
    assert distance_reward(0.0) == 1 and distance_reward(0.25) > 0
    seen = set()
    for i in range(18):
        cfg = replace(PitchConfig(), horizon=0.1 if i == 17 else 8.0)
        raw = FootballEnv(cfg, bank="train")
        w = TerminalDistanceReward(FootballEnv(cfg, bank="train"))
        opts = {"scenario_id": BANKS["train"].start + i}
        obs, info = raw.reset(seed=711, options=opts)
        other, info2 = w.reset(seed=711, options=opts)
        np.testing.assert_array_equal(obs, other)
        assert info == info2
        pol = greedy(cfg) if i % 2 else stationary
        while True:
            a = pol(obs)
            obs, base, term, trunc, info = raw.step(a)
            other, reward, t2, u2, wrapped = w.step(a)
            np.testing.assert_array_equal(obs, other)
            for k, v in vars(raw.state).items():
                np.testing.assert_equal(v, getattr(w.env.state, k))
            assert (t2, u2) == (term, trunc) and all(
                wrapped[k] == v for k, v in info.items()
            )
            d = (
                2 * abs(raw.state.ball[0] - raw.state.keeper[0]) / 25
                + abs(raw.state.ball[1] - raw.state.keeper[1]) / 12
            )
            assert (
                reward
                == wrapped["training_reward"]
                == pytest.approx(2 * math.exp(-3 * d * d) - 1 if term else 0)
            )
            assert base == wrapped["base_reward"]
            if term or trunc:
                seen.add(info["outcome"])
                break
    assert {"goal", "save", "interception", "truncated"} <= seen


def test_rounded_box_endpoints_retain_distinct_preimages(tmp_path):
    env = FootballEnv(bank="train")
    model = TransformedPPO(
        TransformedPolicy,
        env,
        n_steps=32,
        batch_size=16,
        n_epochs=1,
        seed=23,
        device="cpu",
        policy_kwargs={"net_arch": [8]},
    )
    with torch.no_grad():
        model.policy.action_net.weight.zero_()
        model.policy.action_net.bias.copy_(torch.tensor([20.0, -20.0]))
    audit = ActionAudit(False)
    model.learn(32, callback=audit)
    buf = model.rollout_buffer
    assert np.all(buf.actions == np.array([1.0, -1.0]))
    assert (buf.latents[:, 0].std(axis=0) > 0.3).all()
    assert np.isfinite(buf.log_probs).all() and buf.log_probs.std() > 0
    assert audit.intervals[0]["max_preupdate_ratio_error"] < 1e-5
    model.get_env().close()
