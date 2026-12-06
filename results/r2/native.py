"""Native SAC observation and the registered early actor-freeze exception, SB3 2.7.1."""

import hashlib
import math

import numpy as np
import torch
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.utils import polyak_update
from torch.nn import functional as F

THAW_AFTER = 10_240
GRADIENT_PERIOD = 128


def require(condition, message):
    if not condition:
        raise ValueError(message)


def actor_hash(model):
    digest = hashlib.sha256()
    for value in model.actor.state_dict().values():
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class ReplayExposure:
    """Observe exactly the indices selected by ReplayBuffer.sample, including repeats."""

    def __init__(self, model):
        buffer = model.replay_buffer
        require(
            type(buffer) is ReplayBuffer and buffer.n_envs == 1, "single native replay"
        )
        require(not buffer.full and buffer.pos == 0, "attach to empty replay")
        self.tags = np.zeros(buffer.buffer_size, dtype=np.int32)
        self.records = []
        self.transitions = self.row_draws = 0
        native_add, native_get_samples = buffer.add, buffer._get_samples

        def add(obs, next_obs, action, reward, done, infos):
            info = infos[0]
            slot = buffer.pos
            native_add(obs, next_obs, action, reward, done, infos)
            self.transitions += 1
            self.tags[slot] = 0
            if info["outcome"] == "interception":
                require(
                    bool(done[0]) and not info.get("TimeLimit.truncated", False),
                    "interception must be a true terminal",
                )
                self.records.append(
                    dict(
                        transition=self.transitions,
                        scenario_id=int(info["scenario_id"]),
                        samples=0,
                        first_sample_step=None,
                        last_sample_step=None,
                    )
                )
                self.tags[slot] = len(self.records)

        def get_samples(batch_inds, env=None):
            batch = native_get_samples(batch_inds, env=env)
            self.row_draws += len(batch_inds)
            tags = self.tags[batch_inds]
            for tag in tags[tags != 0]:
                record = self.records[tag - 1]
                if record["samples"] == 0:
                    record["first_sample_step"] = model.num_timesteps
                record["samples"] += 1
                record["last_sample_step"] = model.num_timesteps
            return batch

        buffer.add, buffer._get_samples = add, get_samples


def frozen_update(model, gradient_steps, batch_size):
    """Same entropy, critic and target updates and random draws as native SAC.train.

    This specialization requires single-step native SAC, no gSDE, separate actor/critic
    features, and one gradient update per collection. Omit the actor objective entirely.
    """
    require(gradient_steps == 1 and batch_size == model.batch_size, "update schedule")
    model.policy.set_training_mode(True)
    model._update_learning_rate(
        [model.actor.optimizer, model.critic.optimizer, model.ent_coef_optimizer]
    )
    data = model.replay_buffer.sample(batch_size, env=model._vec_normalize_env)
    with torch.no_grad():
        _, log_prob = model.actor.action_log_prob(data.observations)
        alpha = model.log_ent_coef.detach().exp()
    alpha_loss = -(
        model.log_ent_coef * (log_prob.reshape(-1, 1) + model.target_entropy).detach()
    ).mean()
    model.ent_coef_optimizer.zero_grad()
    alpha_loss.backward()
    model.ent_coef_optimizer.step()

    with torch.no_grad():
        action, next_log_prob = model.actor.action_log_prob(data.next_observations)
        min_q = (
            torch.cat(model.critic_target(data.next_observations, action), dim=1)
            .min(dim=1, keepdim=True)
            .values
        )
        discounted = data.discounts if data.discounts is not None else model.gamma
        target = data.rewards + (1 - data.dones) * discounted * (
            min_q - alpha * next_log_prob.reshape(-1, 1)
        )
    q = model.critic(data.observations, data.actions)
    critic_loss = 0.5 * sum(F.mse_loss(q_i, target) for q_i in q)
    model.critic.optimizer.zero_grad()
    critic_loss.backward()
    model.critic.optimizer.step()
    polyak_update(
        model.critic.parameters(), model.critic_target.parameters(), model.tau
    )
    polyak_update(model.batch_norm_stats, model.batch_norm_stats_target, 1.0)
    model._n_updates += 1
    model.logger.record("train/n_updates", model._n_updates, exclude="tensorboard")
    model.logger.record("train/ent_coef", alpha.item())
    model.logger.record("train/ent_coef_loss", alpha_loss.item())
    model.logger.record("train/critic_loss", critic_loss.item())


class Monitor:
    def __init__(self, model, freeze):
        self.model = model
        self.freeze = freeze
        self.frozen = freeze
        self.initial_actor = actor_hash(model)
        self.exposure = ReplayExposure(model)
        self.optimizers = dict(
            actor=model.actor.optimizer,
            critic=model.critic.optimizer,
            alpha=model.ent_coef_optimizer,
        )
        self.steps = dict.fromkeys(self.optimizers, 0)
        self.gradients = {
            name: dict(count=0, sum_l2=0.0, max_l2=0.0) for name in self.steps
        }
        self.freeze_updates = 0
        self.thaw_step = None
        require(
            all(opt is not None and not opt.state for opt in self.optimizers.values()),
            "empty native optimizers",
        )
        require(
            not model.use_sde
            and model.target_entropy == -2.0
            and model.target_update_interval == 1,
            "registered actor distribution, target entropy and target schedule",
        )
        require(
            not {id(p) for p in model.actor.parameters()}
            & {
                id(p)
                for p in list(model.critic.parameters())
                + list(model.critic_target.parameters())
            },
            "separate actor and critic parameters",
        )
        for name, optimizer in self.optimizers.items():
            optimizer.register_step_pre_hook(self.observe_step(name))
        native_train = model.train
        if freeze:
            require(
                all(p.grad is None for p in model.actor.parameters()),
                "stale prefit gradient",
            )
            model.actor.requires_grad_(False)

        def train(gradient_steps, batch_size):
            if self.frozen:
                if model.num_timesteps <= THAW_AFTER:
                    frozen_update(model, gradient_steps, batch_size)
                    self.freeze_updates += 1
                    return
                self.check_frozen()
                model.actor.requires_grad_(True)
                self.frozen = False
                self.thaw_step = model.num_timesteps
            native_train(gradient_steps, batch_size)

        model.train = train

    def observe_step(self, name):
        def record(optimizer, args, kwargs):
            # The same native update indices are sampled in both arms. Skipped actor
            # steps have no gradient measurement, including at the freeze boundary.
            self.steps[name] += 1
            if (self.model._n_updates + 1) % GRADIENT_PERIOD == 0:
                params = [
                    p
                    for group in optimizer.param_groups
                    for p in group["params"]
                    if p.grad is not None
                ]
                require(params, "empty optimizer gradient")
                norm = math.sqrt(
                    sum(p.grad.detach().double().square().sum().item() for p in params)
                )
                require(math.isfinite(norm), "nonfinite optimizer gradient")
                stats = self.gradients[name]
                stats["count"] += 1
                stats["sum_l2"] += norm
                stats["max_l2"] = max(stats["max_l2"], norm)

        return record

    def check_frozen(self):
        require(
            actor_hash(self.model) == self.initial_actor
            and not self.model.actor.optimizer.state,
            "actor changed during freeze",
        )
        require(
            all(
                p.grad is None and not p.requires_grad
                for p in self.model.actor.parameters()
            ),
            "actor gradient during freeze",
        )

    def report(self):
        model = self.model
        if self.frozen:
            self.check_frozen()
        total = model._n_updates
        expected = dict(actor=total - self.freeze_updates, critic=total, alpha=total)
        require(self.steps == expected, "native optimizer hook counts")
        for name, optimizer in self.optimizers.items():
            counts = {int(state["step"].item()) for state in optimizer.state.values()}
            require(
                counts == ({expected[name]} if expected[name] else set()),
                "native Adam count",
            )
        require(
            self.exposure.row_draws == total * model.batch_size, "replay sample census"
        )
        return dict(
            optimizer_steps=dict(self.steps),
            native_updates=total,
            gradient_period=GRADIENT_PERIOD,
            gradient_l2={k: v.copy() for k, v in self.gradients.items()},
            freeze_updates=self.freeze_updates,
            thaw_update_at_transition=self.thaw_step,
            initial_actor_sha256=self.initial_actor,
            actor_sha256=actor_hash(model),
            replay_row_draws=self.exposure.row_draws,
            replay_transitions=self.exposure.transitions,
            interception_exposures=[r.copy() for r in self.exposure.records],
        )


def attach(model, freeze: bool):
    return Monitor(model, freeze)
