"""BC and IQL on frozen transitions. This module has no collection or evaluation entry point."""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from .offline_data import (
    BEHAVIORS,
    CONFIG,
    SPLITS,
    array_hash,
    config,
    coverage,
    file_hash,
    load_frozen,
    require,
    schedule,
    validate,
    write_json,
)


def mlp(inputs, hidden, outputs):
    layers = []
    for width in hidden:
        layers.extend([nn.Linear(inputs, width), nn.ReLU()])
        inputs = width
    return nn.Sequential(*layers, nn.Linear(inputs, outputs))


class LogPhi(torch.autograd.Function):
    """Torch log-CDF forward; use erfcx for the inverse Mills ratio in the negative tail."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.special.log_ndtr(x)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        negative = x.clamp_max(0)
        positive = x.clamp_min(0)
        left = math.sqrt(2 / math.pi) / torch.special.erfcx(-negative / math.sqrt(2))
        right = torch.exp(
            -0.5 * positive.square()
            - 0.5 * math.log(2 * math.pi)
            - torch.special.log_ndtr(positive)
        )
        return grad * torch.where(x < 0, left, right)


def log_likelihood(loc, scale, action):
    """Log density on the open interval and log atom mass at each exact endpoint."""
    require(
        torch.isfinite(action).all() and (action.abs() <= 1).all(),
        "action outside likelihood support",
    )
    loc, scale, action = loc.double(), scale.double(), action.double()
    interior = (
        -0.5 * ((action - loc) / scale).square()
        - scale.log()
        - 0.5 * math.log(2 * math.pi)
    )
    lower = LogPhi.apply((-1 - loc) / scale)
    upper = LogPhi.apply((loc - 1) / scale)
    return torch.where(
        action == -1, lower, torch.where(action == 1, upper, interior)
    ).sum(-1)


class Actor(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.location = mlp(14, c["actor_hidden"], 2)
        self.lo, self.hi = map(math.log, (c["sigma_min"], c["sigma_max"]))
        fraction = (math.log(c["sigma_init"]) - self.lo) / (self.hi - self.lo)
        self.raw_scale = nn.Parameter(
            torch.full((2,), math.log(fraction / (1 - fraction)))
        )

    def scale(self):
        return torch.exp(self.lo + (self.hi - self.lo) * self.raw_scale.sigmoid())

    def log_prob(self, s, a):
        return log_likelihood(self.location(s), self.scale(), a)

    def forward(self, s):
        return self.location(s).clamp(-1, 1)


def expectile(q, v, tau):
    u = q.detach() - v
    return torch.where(u >= 0, tau, 1 - tau) * u.square()


@torch.no_grad()
def weights(q, v, c):
    cap = c["weight_cap"]
    return (
        (c["advantage_multiplier"] * (q - v))
        .clamp_max(math.log(cap))
        .exp()
        .clamp_max(cap)
    )


@torch.no_grad()
def bellman(reward, terminated, next_v, gamma):
    return reward + gamma * (~terminated) * next_v


@torch.no_grad()
def polyak(target, online, tau):
    for slow, fast in zip(target.parameters(), online.parameters(), strict=True):
        slow.lerp_(fast, tau)


def tensor_hash(module):
    return array_hash(
        {k: t.detach().cpu().numpy() for k, t in module.state_dict().items()}
    )


def adam(module, c):
    return torch.optim.Adam(
        module.parameters(),
        lr=c["lr"],
        betas=tuple(c["betas"]),
        eps=c["eps"],
        weight_decay=c["weight_decay"],
    )


def step(loss, optimizer):
    require(torch.isfinite(loss), "nonfinite objective")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    params = [p for group in optimizer.param_groups for p in group["params"]]
    require(
        all(p.grad is not None and torch.isfinite(p.grad).all() for p in params),
        "nonfinite/missing gradient",
    )
    optimizer.step()
    require(all(torch.isfinite(p).all() for p in params), "nonfinite parameter")
    optimizer.zero_grad(set_to_none=True)


class Learner(nn.Module):
    def __init__(self, method, seed, c):
        super().__init__()
        require(method in ("bc", "iql"), "unknown learner")
        self.c, self.method = c, method
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.actor = Actor(c)
            self.optimizers = {"actor": adam(self.actor, c)}
            if method == "iql":
                torch.manual_seed(c["critic_seed_base"] + seed)
                hidden = c["critic_value_hidden"]
                self.critics = nn.ModuleList([mlp(16, hidden, 1) for _ in range(2)])
                self.targets = copy.deepcopy(self.critics).requires_grad_(False)
                self.value = mlp(14, hidden, 1)
                self.optimizers.update(
                    value=adam(self.value, c), joint_critics=adam(self.critics, c)
                )

    def q_pair(self, critics, state, action):
        sa = torch.cat([state, action], dim=1)
        return tuple(q(sa).squeeze(-1) for q in critics)

    def update(self, b):
        s, a = b["obs"], b["action"]
        if self.method == "bc":
            step(-self.actor.log_prob(s, a).mean(), self.optimizers["actor"])
            return
        with torch.no_grad():
            q = torch.minimum(*self.q_pair(self.targets, s, a))
        step(
            expectile(q, self.value(s).squeeze(-1), self.c["expectile"]).mean(),
            self.optimizers["value"],
        )
        with torch.no_grad():
            w = weights(q, self.value(s).squeeze(-1), self.c)
        step(-(w * self.actor.log_prob(s, a)).mean(), self.optimizers["actor"])
        with torch.no_grad():
            y = bellman(
                b["reward"],
                b["terminated"],
                self.value(b["next_obs"]).squeeze(-1),
                self.c["gamma"],
            )
        q1, q2 = self.q_pair(self.critics, s, a)
        step(
            (q1 - y).square().mean() + (q2 - y).square().mean(),
            self.optimizers["joint_critics"],
        )
        polyak(self.targets, self.critics, self.c["polyak"])

    def counters(self):
        result = {}
        for name, opt in self.optimizers.items():
            counts = {int(v["step"]) for v in opt.state.values()}
            require(len(counts) == 1, "inconsistent Adam tensor counters")
            result[name] = counts.pop()
        return result

    @torch.no_grad()
    def diagnostics(self, b):
        s, a = b["obs"], b["action"]
        logp = self.actor.log_prob(s, a)
        pred = self.actor(s)
        result = dict(
            rows=len(s),
            nll=float(-logp.mean()),
            action_rmse=float((pred - a).square().mean().sqrt()),
            saturation=float((pred.abs() == 1).float().mean()),
            scale=self.actor.scale().tolist(),
        )
        if self.method == "iql":
            v = self.value(s).squeeze(-1)
            q = torch.minimum(*self.q_pair(self.targets, s, a))
            q1, q2 = self.q_pair(self.critics, s, a)
            w = weights(q, v, self.c)
            y = bellman(
                b["reward"],
                b["terminated"],
                self.value(b["next_obs"]).squeeze(-1),
                self.c["gamma"],
            )
            quantiles = torch.tensor([0, 0.25, 0.5, 0.75, 1])
            result.update(
                value_loss=float(expectile(q, v, self.c["expectile"]).mean()),
                actor_loss=float(-(w * logp).mean()),
                critic_loss=float((q1 - y).square().mean() + (q2 - y).square().mean()),
                target_q_range=[float(q.min()), float(q.max())],
                value_range=[float(v.min()), float(v.max())],
                advantage_quantiles=torch.quantile(q - v, quantiles).tolist(),
                weight_quantiles=torch.quantile(w, quantiles).tolist(),
                cap_fraction=float((w == self.c["weight_cap"]).float().mean()),
                ess=float(w.sum().square() / w.square().sum()) if w.any() else 0.0,
            )
        return result


def fit(dataset, manifest_sha256, output, *, method, seed, kind):
    cfg = config()
    c = cfg["learning"]
    require(
        kind in ("synthetic", "official"), "only synthetic or frozen official fitting"
    )
    if kind == "official":
        require(seed in c["seeds"], "official seed")
    else:
        require(seed == cfg["preflight"]["synthetic_seed"], "synthetic seed")
    updates = c["updates"] if kind == "official" else cfg["preflight"]["updates"]
    arrays, m = load_frozen(dataset, manifest_sha256)
    require(m["kind"] == kind, "dataset kind mismatch")
    if kind == "official":
        for name in ("inventory", "plan"):
            require(
                file_hash(dataset / f"{name}.json")
                == m["provenance"][name + "_sha256"],
                name + " hash",
            )
        excluded = json.loads((dataset / "inventory.json").read_text())["ids"]
        plan = schedule(cfg, excluded)
        episodes = validate(arrays, plan=plan, excluded=excluded)
        require(
            not coverage(arrays, episodes, cfg, official=True)["issues"],
            "official pre-fit coverage",
        )
    rows = np.flatnonzero(arrays["split"] == 0)
    require(
        len(rows) > 0
        and np.any(arrays["split"] == 1)
        and not np.any(arrays["split"] == 2),
        "fitting partitions",
    )
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(c["torch_threads"])
    model = Learner(method, seed, c).cpu()
    start = tensor_hash(model.actor)
    rng = np.random.default_rng(c["row_seed_base"] + seed)
    indices = hashlib.sha256()
    tensors = {
        k: torch.tensor(arrays[k], device="cpu")
        for k in ("obs", "action", "reward", "next_obs", "terminated")
    }

    def batch(index):
        return {k: t[index] for k, t in tensors.items()}

    diagnostics = []

    def log(update):
        for part in (0, 1):
            mask = arrays["split"] == part
            groups = {"all": mask}
            for i, label in enumerate(BEHAVIORS):
                for phase in (0, 1):
                    groups[f"{label}/phase{phase}"] = (
                        mask
                        & (arrays["behavior"] == i)
                        & (arrays["obs"][:, 12] == phase)
                    )
            diagnostics.append(
                dict(
                    update=update,
                    partition=SPLITS[part],
                    groups={
                        key: model.diagnostics(batch(np.flatnonzero(group)))
                        for key, group in groups.items()
                        if group.any()
                    },
                )
            )

    log(0)
    seconds = 0.0
    wall = time.perf_counter()
    for update in range(1, updates + 1):
        tick = time.perf_counter()
        selected = rng.choice(rows, size=c["batch_size"], replace=True)
        indices.update(selected.astype("<i8", copy=False).tobytes())
        model.update(batch(selected))
        seconds += time.perf_counter() - tick
        if update % c["diagnostic_interval"] == 0 or update == updates:
            log(update)
    counters = model.counters()
    require(all(v == updates for v in counters.values()), "Adam step count")
    ckpt = output / "checkpoint.pt"
    with ckpt.open("xb") as f:
        torch.save(
            dict(
                method=method,
                seed=seed,
                kind=kind,
                config_sha256=file_hash(CONFIG),
                manifest_sha256=manifest_sha256,
                state=model.state_dict(),
                optimizers={k: o.state_dict() for k, o in model.optimizers.items()},
            ),
            f,
        )
    loaded = torch.load(ckpt, map_location="cpu", weights_only=True)
    restored = Learner(method, seed, c)
    restored.load_state_dict(loaded["state"], strict=True)
    for k, opt in restored.optimizers.items():
        opt.load_state_dict(loaded["optimizers"][k])
    with torch.no_grad():
        pred = model.actor(tensors["obs"])
        require(torch.isfinite(pred).all() and (pred.abs() <= 1).all(), "action bounds")
        require(
            torch.equal(pred, restored.actor(tensors["obs"]))
            and tensor_hash(model) == tensor_hash(restored)
            and restored.counters() == counters,
            "checkpoint parity",
        )
    after, _ = load_frozen(dataset, manifest_sha256)
    require(array_hash(after) == array_hash(arrays), "dataset changed while fitting")
    write_json(output / "diagnostics.json", diagnostics)
    report = dict(
        kind=kind,
        method=method,
        seed=seed,
        device="cpu",
        torch_threads=torch.get_num_threads(),
        config_sha256=file_hash(CONFIG),
        manifest_sha256=manifest_sha256,
        partition_hashes=m["partition_hashes"],
        initial_actor_sha256=start,
        row_indices_sha256=indices.hexdigest(),
        final_model_sha256=tensor_hash(model),
        final_actor_sha256=tensor_hash(model.actor),
        prediction_sha256=array_hash({"action": pred.numpy()}),
        checkpoint_sha256=file_hash(ckpt),
        diagnostics_sha256=file_hash(output / "diagnostics.json"),
        updates=updates,
        counters=counters,
        optimizer_loop_seconds=seconds,
        loop_diagnostics_and_reload_seconds=time.perf_counter() - wall,
        reload_equal_actions=len(pred),
        dataset_before=m["array_sha256"],
        dataset_after=array_hash(after),
    )
    write_json(output / "run.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize-official-fit", action="store_true")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--method", choices=["bc", "iql"])
    parser.add_argument("--seed", type=int, choices=[0, 1, 2])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not args.authorize_official_fit:
        parser.print_help()
        return
    if None in (
        args.dataset,
        args.manifest_sha256,
        args.output,
        args.method,
        args.seed,
    ):
        parser.error(
            "official fit requires frozen dataset, manifest digest, method, seed and fresh output"
        )
    fit(
        args.dataset,
        args.manifest_sha256,
        args.output,
        method=args.method,
        seed=args.seed,
        kind="official",
    )


if __name__ == "__main__":
    main()
