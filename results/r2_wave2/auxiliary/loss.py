"""Separate imitation gradient accumulated into the one native SAC actor Adam step."""

import hashlib
import time

import numpy as np
import torch


class Imitation:
    def __init__(self, actor, obs, actions, seed):
        self.actor, self.obs, self.actions = actor, obs, actions
        self.rng = np.random.Generator(np.random.PCG64(seed))
        self.batches = 0
        self.loss_sum = self.seconds = 0.0
        self.index_hash = hashlib.sha256()
        actor.optimizer.register_step_pre_hook(self.add_gradient)

    def add_gradient(self, optimizer, args, kwargs):
        start = time.monotonic()
        idx = self.rng.integers(len(self.obs), size=128, dtype=np.int64)
        # Native SAC has already backpropagated its actor objective. The Adam
        # update below the hook consumes the sum of both gradients exactly once.
        with torch.enable_grad():
            mu, _, _ = self.actor.get_action_dist_params(self.obs[idx])
            loss = torch.nn.functional.mse_loss(mu.tanh(), self.actions[idx])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite imitation MSE")
            (0.10 * loss).backward()
        self.index_hash.update(idx.astype("<i8", copy=False).tobytes())
        self.batches += 1
        self.loss_sum += loss.item()
        self.seconds += time.monotonic() - start

    def report(self):
        return dict(
            batches=self.batches,
            row_draws=128 * self.batches,
            mean_mse=self.loss_sum / self.batches if self.batches else None,
            row_index_sha256=self.index_hash.hexdigest(),
            seconds=self.seconds,
        )
