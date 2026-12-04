"""Analytical unit fixtures. The four bounded optimizer runs are explicitly invoked separately."""

import math

import numpy as np
import pytest
import torch

from football_rl import offline_learning as ol
from football_rl.offline_data import config, file_hash, freeze
from test_offline_data import synthetic_arrays


def test_phase_a_arithmetic():
    c = config()["learning"]
    q = torch.minimum(torch.tensor([0.4]), torch.tensor([0.7]))
    assert q.item() == pytest.approx(0.4)
    u = torch.tensor([2.0, -2.0])
    torch.testing.assert_close(
        ol.expectile(u, torch.zeros(2), 0.8), torch.tensor([3.2, 0.8])
    )
    w = ol.weights(
        torch.tensor([0.0, 2.0], requires_grad=True),
        torch.zeros(2, requires_grad=True),
        c,
    )
    assert w.tolist() == [1.0, 100.0] and not w.requires_grad
    y = ol.bellman(
        torch.tensor([-1.0, 0.0]),
        torch.tensor([True, False]),
        torch.full((2,), 0.5, requires_grad=True),
        0.99,
    )
    assert not y.requires_grad
    torch.testing.assert_close(y, torch.tensor([-1.0, 0.495]))
    slow, fast = (torch.nn.Linear(1, 1, bias=False) for _ in range(2))
    with torch.no_grad():
        slow.weight.fill_(2)
        fast.weight.fill_(4)
    ol.polyak(slow, fast, 0.005)
    assert slow.weight.item() == pytest.approx(2.01) and fast.weight.item() == 4.0


@pytest.mark.parametrize(
    "a",
    [
        -1.0,
        1.0,
        0.0,
        -0.7,
        0.7,
        np.nextafter(np.float32(-1), np.float32(0)),
        np.nextafter(np.float32(1), np.float32(0)),
    ],
)
def test_density_atoms_and_interior_neighbors(a):
    loc = torch.zeros(1, 1, requires_grad=True)
    sigma = torch.ones(1, requires_grad=True)
    action = torch.tensor([[a]], dtype=torch.float32)
    actual = ol.log_likelihood(loc, sigma, action)
    a = action.item()
    expected = (
        math.log(0.5 * math.erfc(1 / math.sqrt(2)))
        if abs(a) == 1
        else -0.5 * (math.log(2 * math.pi) + a * a)
    )
    assert actual.item() == pytest.approx(expected, abs=1e-12)
    actual.sum().backward()
    assert torch.isfinite(loc.grad).all() and torch.isfinite(sigma.grad).all()


@pytest.mark.parametrize("mean", [-10000.0, 10000.0])
def test_extreme_finite_tails(mean):
    # Independent Mills ratio bounds: phi(x)*x/(x*x+1) < Phi(-x) < phi(x)/x.
    loc = torch.tensor([[mean]], dtype=torch.float64, requires_grad=True)
    scale = torch.tensor([0.05], dtype=torch.float64, requires_grad=True)
    sign = math.copysign(1, mean)
    x = (abs(mean) + 1) / 0.05
    val = ol.log_likelihood(loc, scale, torch.tensor([[-sign]]))
    upper = -0.5 * (x * x + math.log(2 * math.pi)) - math.log(x)
    assert upper - math.log1p(1 / x**2) - 1e-5 <= val.item() <= upper + 1e-5
    val.sum().backward()
    assert loc.grad.item() == pytest.approx(-sign * x / 0.05, rel=1e-8)
    assert scale.grad.item() == pytest.approx(x * x / 0.05, rel=1e-8)


def test_pairing_targets_scale_and_support():
    c = config()["learning"]
    for seed in c["seeds"]:
        bc, iql = (ol.Learner(method, seed, c) for method in ("bc", "iql"))
        assert ol.tensor_hash(bc.actor) == ol.tensor_hash(iql.actor)
        assert ol.tensor_hash(iql.targets) == ol.tensor_hash(iql.critics)
        assert ol.tensor_hash(iql.targets[0]) != ol.tensor_hash(iql.targets[1])
        assert all(not p.requires_grad for p in iql.targets.parameters())
    assert bc.actor.scale().tolist() == pytest.approx([0.3, 0.3])
    with torch.no_grad():
        bc.actor.raw_scale.copy_(torch.tensor([-1000, 1000]))
        bc.actor.location[-1].bias.copy_(torch.tensor([-1000, 1000]))
        assert bc.actor.scale().tolist() == pytest.approx([0.05, 1])
        assert bc.actor(torch.zeros(1, 14)).tolist() == [[-1.0, 1.0]]
    with pytest.raises(ValueError, match="support"):
        bc.actor.log_prob(torch.zeros(1, 14), torch.tensor([[0.0, 1.1]]))


def test_update_gradient_isolation_query_actions_and_order(monkeypatch):
    c = config()["learning"]
    m = ol.Learner("iql", 7, c)
    b = {k: torch.tensor(v[:5]) for k, v in synthetic_arrays().items()}
    with torch.no_grad():
        for critic, constant in zip(m.targets, (0.4, 0.7)):
            critic[-1].weight.zero_()
            critic[-1].bias.fill_(constant)
    events = []
    values = []
    orig_q = m.q_pair

    def check_q(critics, s, a):
        assert s is b["obs"] and a is b["action"]
        events.append("target Q" if critics is m.targets else "online Q")
        return orig_q(critics, s, a)

    monkeypatch.setattr(m, "q_pair", check_q)

    def inspect_step(loss, opt):
        name = next(k for k, v in m.optimizers.items() if v is opt)
        events.append(name)
        loss.backward()
        live = {id(p) for p in m.parameters() if p.grad is not None}
        expected = {id(p) for group in opt.param_groups for p in group["params"]}
        assert live == expected
        opt.zero_grad(set_to_none=True)
        # Analytical perturbation models a completed value step without another fit.
        if name == "value":
            with torch.no_grad():
                m.value[-1].bias.add_(1)
                values.append(m.value(b["obs"]).squeeze(-1).clone())

    monkeypatch.setattr(ol, "step", inspect_step)
    original_weights = ol.weights

    def check_weights(q, v, cfg):
        torch.testing.assert_close(v, values[0])
        torch.testing.assert_close(q, torch.full_like(q, 0.4))
        assert not q.requires_grad and not v.requires_grad
        return original_weights(q, v, cfg)

    monkeypatch.setattr(ol, "weights", check_weights)
    monkeypatch.setattr(ol, "polyak", lambda *args: events.append("Polyak"))
    m.update(b)
    assert events == [
        "target Q",
        "value",
        "actor",
        "online Q",
        "joint_critics",
        "Polyak",
    ]


def test_refuse_empirical_and_reused_output(tmp_path):
    dataset = tmp_path / "fixture"
    dataset.mkdir()
    arrays = synthetic_arrays()
    freeze(
        dataset, arrays, kind="empirical-smoke", plan=None, excluded=(), provenance={}
    )
    sha = file_hash(dataset / "manifest.json")
    with pytest.raises(ValueError, match="kind mismatch"):
        ol.fit(
            dataset, sha, tmp_path / "forbidden", method="bc", seed=0, kind="official"
        )
    assert not (tmp_path / "forbidden").exists()
    output = tmp_path / "already-claimed"
    output.mkdir()
    data = tmp_path / "synthetic"
    data.mkdir()
    freeze(data, arrays, kind="synthetic", plan=None, excluded=(), provenance={})
    with pytest.raises(FileExistsError):
        ol.fit(
            data,
            file_hash(data / "manifest.json"),
            output,
            method="bc",
            seed=config()["preflight"]["synthetic_seed"],
            kind="synthetic",
        )
