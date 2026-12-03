"""Opt-in paired Sandbox B runs with the existing sparse PPO training pipeline."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .action_sandbox import ActionAudit, run_cell
from .ppo_actions import TanhNormal
from .training import optimizer_counts


def resolved_config(root, condition, seed):
    path = root / "configs/m2_optimization_sandbox.json"
    plan = json.loads(path.read_text())
    base = json.loads((root / plan["base_config"]).read_text())
    spec = plan["conditions"][condition]
    assert base["evaluation_interval"] == plan["evaluation_interval"]
    base.update(
        config_id=f"{plan['config_id']}-{condition}",
        policy_seed=seed,
        scenario_stream_seed=dict(plan["seeds"])[seed],
        extended_steps=plan["steps"],
        ppo={**base["ppo"], **spec["ppo"]},
    )
    return path, plan, base, spec["variant"]


def entropy_accuracy(mean_range, sigma_range):
    """Compare float32 policy entropy and autograd with independent float64 integration.

    The 1-D axes factorize. Cover the enclosing rectangle of evaluated optimizer
    minibatches, including both extrema and the symmetry point when in range.
    """
    means = np.linspace(*mean_range, 33)
    if mean_range[0] <= 0 <= mean_range[1]:
        means = np.unique(np.append(means, 0))
    mus, sigmas = np.meshgrid(means, np.linspace(*sigma_range, 9))
    m = torch.tensor(mus.ravel()[:, None], dtype=torch.float32, requires_grad=True)
    l = torch.tensor(
        np.log(sigmas.ravel()[:, None]), dtype=torch.float32, requires_grad=True
    )
    dist = TanhNormal(1).proba_distribution(m, l)
    h = dist.entropy()
    gm, gl = torch.autograd.grad(h.sum(), (m, l))
    # Evaluate the reference at the same float32 inputs, using standard-normal z.
    mu = m.detach().double().numpy()
    sig = np.exp(l.detach().double().numpy())
    z = np.linspace(-10, 10, 2001)
    weights = np.exp(-(z**2) / 2) / np.sqrt(2 * np.pi)
    u = mu + sig * z
    log_j = 2 * (np.log(2) - np.logaddexp(u, -u))

    def integrate(values):
        return np.trapezoid(values * weights, z, axis=-1)

    reference = (
        np.log(sig[:, 0]) + 0.5 * np.log(2 * np.pi * np.e) + integrate(log_j),
        integrate(-2 * np.tanh(u)),
        1 + integrate(-2 * np.tanh(u) * sig * z),
    )
    errors = [
        float(np.abs(a.detach().numpy().ravel() - b).max())
        for a, b in zip((h, gm, gl), reference, strict=True)
    ]
    return dict(
        grid_points=len(mu),
        mean_range=mean_range,
        sigma_range=sigma_range,
        max_abs_error=dict(zip(("entropy", "d_mean", "d_log_sd"), errors, strict=True)),
    )


class OptimizationAudit(ActionAudit):
    """Observe actual optimizer work and entropy arguments without consuming RNG."""

    def __init__(self):
        super().__init__(distance=False)
        self.rollouts = []
        self.pending = False
        self.hook = None

    def _on_training_start(self):
        self.rollouts = []

    def _observe_head(self, module, inputs, output):
        with torch.no_grad():
            sigma = self.model.policy.log_std.exp()
            self.bounds[0] = min(self.bounds[0], output.min().item())
            self.bounds[1] = max(self.bounds[1], output.max().item())
            self.bounds[2] = min(self.bounds[2], sigma.min().item())
            self.bounds[3] = max(self.bounds[3], sigma.max().item())
            self.batches += 1

    def _finish_update(self):
        if not self.pending:
            return
        if self.hook is not None:
            self.hook.remove()
            self.hook = None
        row = self.rollouts[-1]
        row["actual_steps"] = optimizer_counts(self.model)["actor_value"] - self.before
        row["epochs_attempted"] = self.model._n_updates - self.epochs_before
        row["kl_stopped"] = row["actual_steps"] < row["nominal_steps"]
        if row["kl_stopped"]:
            assert self.model.target_kl is not None
        if self.model.ent_coef:
            assert self.batches == row["actual_steps"] + int(row["kl_stopped"])
            row.update(
                mean_range=self.bounds[:2],
                sigma_range=self.bounds[2:],
                optimization_batches=self.batches,
            )
        self.pending = False

    def _on_rollout_start(self):
        self._finish_update()

    def _on_rollout_end(self):
        super()._on_rollout_end()
        m, buf = self.model, self.model.rollout_buffer
        self.before = (
            optimizer_counts(m)["actor_value"] if m.policy.optimizer.state else 0
        )
        self.epochs_before = m._n_updates
        assert buf.buffer_size % m.batch_size == 0
        row = dict(
            transitions=m.num_timesteps,
            nominal_steps=buf.buffer_size // m.batch_size * m.n_epochs,
            completed_episodes=sum(x[3] for x in self.block[-buf.buffer_size :]),
        )
        if m.ent_coef:
            policy = m.policy
            obs = torch.as_tensor(buf.observations[:, 0], device=m.device)
            dist = policy.get_distribution(obs)
            loss = -m.ent_coef * dist.entropy().mean()
            head, log_sd = torch.autograd.grad(
                loss, (policy.action_net.weight, policy.log_std)
            )
            row.update(
                entropy_loss_head_grad_norm=head.norm().item(),
                entropy_loss_log_sd_grad_norm=log_sd.norm().item(),
            )
            self.bounds = [np.inf, -np.inf, np.inf, -np.inf]
            self.batches = 0
            self.hook = policy.action_net.register_forward_hook(self._observe_head)
        self.rollouts.append(row)
        self.pending = True

    def _on_training_end(self):
        self._finish_update()
        super()._on_training_end()
        self.intervals[-1]["optimization_rollouts"] = self.rollouts


def run(root, condition, seed):
    path, plan, config, variant = resolved_config(root, condition, seed)
    return run_cell(
        root, path, plan, config, variant, plan["reward"], OptimizationAudit()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=("b1", "b2", "b3", "b4"))
    parser.add_argument("seed", type=int, choices=(17, 23))
    args = parser.parse_args()
    run(Path.cwd(), args.condition, args.seed)
