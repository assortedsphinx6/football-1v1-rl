"""Hand-built transitions only: no training or evaluation scenario reset."""

import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.logger import configure

sys.path.insert(0, str(Path(__file__).parent))
from native import THAW_AFTER, attach


class SpacesOnly(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, shape=(14,), dtype=np.float32)
    action_space = gym.spaces.Box(-1, 1, shape=(2,), dtype=np.float32)

    def reset(self, **_):
        raise AssertionError("No scenario reset")


def make():
    model = SAC(
        "MlpPolicy",
        SpacesOnly(),
        seed=1962100000,
        device="cpu",
        batch_size=8,
        buffer_size=16,
        policy_kwargs={"net_arch": [32, 32]},
    )
    model.set_logger(configure(format_strings=[]))
    return model


def add_row(model, i, interception=False):
    obs = np.full((1, 14), i / 32, dtype=np.float32)
    model.replay_buffer.add(
        obs,
        obs + 0.01,
        np.array([[0.2, -0.4]], dtype=np.float32),
        np.array([1 if interception else -0.2]),
        np.array([interception]),
        [
            dict(
                outcome="interception" if interception else "ongoing",
                scenario_id=1962100001,
            )
        ],
    )


def fill(model):
    for i in range(12):
        add_row(model, i, i in (4, 7))


def equal_state(x, y):
    if isinstance(x, torch.Tensor):
        assert torch.equal(x, y)
    elif isinstance(x, dict):
        assert x.keys() == y.keys()
        for k in x:
            equal_state(x[k], y[k])
    elif isinstance(x, (tuple, list)):
        assert len(x) == len(y)
        for a, b in zip(x, y):
            equal_state(a, b)
    else:
        assert x == y


@pytest.mark.parametrize("freeze", [False, True])
def test_native_equivalence_freeze_thaw(freeze):
    reference, test = make(), make()
    m = attach(test, freeze)
    fill(reference)
    fill(test)
    # Oracle calls the pinned native implementation also during freeze, then
    # omits only the actor Adam step. It still computes an unused actor gradient.
    real_step = reference.actor.optimizer.step
    initial_hash = m.report()["actor_sha256"]
    previous = {
        k: v.detach().clone() for k, v in reference.critic_target.state_dict().items()
    }
    for j, t in enumerate(
        (THAW_AFTER - 1, THAW_AFTER, THAW_AFTER + 1, THAW_AFTER + 2), 1
    ):
        held = freeze and t <= THAW_AFTER
        reference.actor.optimizer.step = (
            (lambda *args, **kwargs: None) if held else real_step
        )
        reference.num_timesteps = test.num_timesteps = t
        torch.manual_seed(217 + j)
        np.random.seed(19 + j)
        reference.train(1, 8)
        expected_torch_draw = torch.rand(10)
        expected_np_draw = np.random.random(10)
        torch.manual_seed(217 + j)
        np.random.seed(19 + j)
        test.train(1, 8)
        equal_state(expected_torch_draw, torch.rand(10))
        np.testing.assert_array_equal(expected_np_draw, np.random.random(10))
        equal_state(reference.policy.state_dict(), test.policy.state_dict())
        equal_state(reference.log_ent_coef, test.log_ent_coef)
        for a, b in (
            (reference.actor.optimizer, test.actor.optimizer),
            (reference.critic.optimizer, test.critic.optimizer),
            (reference.ent_coef_optimizer, test.ent_coef_optimizer),
        ):
            equal_state(a.state_dict(), b.state_dict())
        report = m.report()
        assert report["optimizer_steps"] == dict(
            actor=j - (min(j, 2) if freeze else 0), critic=j, alpha=j
        )
        assert report["replay_row_draws"] == 8 * j
        assert (report["actor_sha256"] == initial_hash) == held
        assert reference.log_ent_coef.item() != 0
        assert any(
            not torch.equal(v, previous[k])
            for k, v in reference.critic_target.state_dict().items()
        )
        if held:
            assert all(
                p.grad is None and not p.requires_grad for p in test.actor.parameters()
            )
    assert report["thaw_update_at_transition"] == (THAW_AFTER + 1 if freeze else None)


def test_replay_ring_and_multiplicity():
    model = make()
    exp = attach(model, False).exposure
    add_row(model, 0, True)
    for i in range(1, 16):
        add_row(model, i, False)
    model.num_timesteps = 16
    model.replay_buffer._get_samples(np.array([0, 4, 0, 5, 0]))
    add_row(model, 16, True)  # overwrite first interception at same ring position
    model.num_timesteps = 17
    model.replay_buffer._get_samples(np.array([1, 0, 1, 0]))
    assert exp.records == [
        dict(
            transition=1,
            scenario_id=1962100001,
            samples=3,
            first_sample_step=16,
            last_sample_step=16,
        ),
        dict(
            transition=17,
            scenario_id=1962100001,
            samples=2,
            first_sample_step=17,
            last_sample_step=17,
        ),
    ]
    assert exp.row_draws == 9


def test_gradient_checkpoint():
    model = make()
    m = attach(model, False)
    fill(model)
    for t in range(1, 129):
        model.num_timesteps = t
        model.train(1, 8)
    report = m.report()
    assert all(
        s["count"] == 1 and s["max_l2"] > 0 for s in report["gradient_l2"].values()
    )
    assert sum(s["samples"] for s in report["interception_exposures"]) > 0
