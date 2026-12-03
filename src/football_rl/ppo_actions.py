"""PPO action distributions for the unit Box of the goalkeeper. SB3 owns the optimizer."""

import math

import numpy as np
import torch
from torch.nn import functional as F
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.distributions import SquashedDiagGaussianDistribution
from stable_baselines3.common.policies import ActorCriticPolicy


class BoundedMeanPolicy(ActorCriticPolicy):
    """A1 changes only the location of SB3's ordinary diagonal Gaussian."""

    def _get_action_dist_from_latent(self, latent_pi):
        return self.action_dist.proba_distribution(
            self.action_net(latent_pi).tanh(), self.log_std
        )


class TanhNormal(SquashedDiagGaussianDistribution):
    """Unit-Box density. Keep the actual preimage when the sample rounds to ±1."""

    def __init__(self, dim):
        super().__init__(dim)
        nodes, weights = np.polynomial.hermite.hermgauss(32)
        self.nodes = torch.tensor(nodes * math.sqrt(2), dtype=torch.float32)
        self.weights = torch.tensor(weights / math.sqrt(math.pi), dtype=torch.float32)

    @staticmethod
    def log_jacobian(u):
        return 2 * (math.log(2) - u - F.softplus(-2 * u))

    def latent_log_prob(self, u):
        return (self.distribution.log_prob(u) - self.log_jacobian(u)).sum(-1)

    def log_prob(self, actions, gaussian_actions=None):
        if gaussian_actions is None:
            # Action-only callers lack the preimage of a rounded boundary sample.
            one = torch.ones((), device=actions.device, dtype=actions.dtype)
            interior = torch.nextafter(one, torch.zeros_like(one))
            gaussian_actions = torch.atanh(actions.clamp(-interior, interior))
        return self.latent_log_prob(gaussian_actions)

    def entropy(self):
        # H(tanh U) = H(U) + E[log J(U)]. Independent 1-D Gauss-Hermite integrals.
        d = self.distribution
        u = d.mean.unsqueeze(-1) + d.stddev.unsqueeze(-1) * self.nodes.to(d.mean)
        expected = self.log_jacobian(u) @ self.weights.to(d.mean)
        return (d.entropy() + expected).sum(-1)


class TransformedPolicy(ActorCriticPolicy):
    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        if self.use_sde or not (
            np.all(self.action_space.low == -1) and np.all(self.action_space.high == 1)
        ):
            raise ValueError("A2 requires independent noise and the unit Box")
        self.action_dist = TanhNormal(self.action_space.shape[0])

    def forward(self, obs, deterministic=False):
        dist = self.get_distribution(obs)
        action = dist.get_actions(deterministic)
        self.rollout_latent = dist.gaussian_actions.detach()
        return (
            action,
            self.predict_values(obs),
            dist.latent_log_prob(dist.gaussian_actions),
        )

    def evaluate_actions(self, obs, actions):
        dist = self.get_distribution(obs)
        dim = self.action_space.shape[0]
        if actions.shape[-1] == 2 * dim:
            # Minibatch pairs contain the submitted action and its original latent draw.
            log_prob = dist.latent_log_prob(actions[..., dim:])
        else:
            log_prob = dist.log_prob(actions)
        return self.predict_values(obs), log_prob, dist.entropy()


class LatentRolloutBuffer(RolloutBuffer):
    def reset(self):
        super().reset()
        self.latents = np.zeros_like(self.actions)

    def add(self, obs, action, reward, episode_start, value, log_prob):
        self.latents[self.pos] = self.policy.rollout_latent.cpu().numpy()
        super().add(obs, action, reward, episode_start, value, log_prob)

    def _get_samples(self, batch_inds, env=None):
        sample = super()._get_samples(batch_inds, env)
        u = self.to_torch(self.swap_and_flatten(self.latents)[batch_inds])
        return sample._replace(actions=torch.cat((sample.actions, u), dim=-1))


class TransformedPPO(PPO):
    """Bind the extra rollout field, including when reconstructing a saved model."""

    def _setup_model(self):
        self.rollout_buffer_class = LatentRolloutBuffer
        super()._setup_model()
        self.rollout_buffer.policy = self.policy
