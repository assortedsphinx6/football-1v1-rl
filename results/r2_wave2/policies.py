"""Frozen panel custody and native squashed SAC policy sampling."""

from pathlib import Path
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(HERE)]

import numpy as np
import torch
from football_rl.env import FootballEnv
from stable_baselines3.common.torch_layers import FlattenExtractor
from stable_baselines3.sac.policies import Actor
from stable_baselines3 import SAC


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def weights(module):
    digest = hashlib.sha256()
    for k, v in module.state_dict().items():
        digest.update(k.encode())
        digest.update(v.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def prefit_panel(config):
    pitch = json.loads((ROOT / "configs/m3_official.json").read_bytes())
    space = FootballEnv()
    panel = {}
    for seed, expected in config["actors"].items():
        path = HERE / "prefit_actors" / (seed + ".pt")
        assert sha(path) == expected
        features = FlattenExtractor(space.observation_space)
        actor = Actor(
            space.observation_space,
            space.action_space,
            pitch["sac"]["policy_kwargs"]["net_arch"],
            features,
            features.features_dim,
        )
        actor.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True), strict=True
        )
        panel[seed] = actor.requires_grad_(False).eval()
    return panel


def endpoint_path(seed):
    return (
        ROOT.parent
        / "football-1v1-rl/artifacts/m3-official-v1/official-01"
        / f"sac-s{seed}"
        / f"m3-official-v1-sac-official-s{seed}.zip"
    )


def endpoint_panel(config):
    panel = {}
    for seed, expected in config["actors"].items():
        path = endpoint_path(seed)
        assert (
            sha(path)
            == expected
            == json.loads(
                (ROOT / f"results/m3_official/sac-s{seed}/run.json").read_bytes()
            )["checkpoint_sha256"]
        )
        m = SAC.load(path, device="cpu")
        m.policy.requires_grad_(False).eval()
        assert m.log_ent_coef is not None and not m.use_sde
        panel[seed] = m
    return panel


def action(actor, obs, z=None, scale=1.0, *, density=False):
    mu, log_std, _ = actor.get_action_dist_params(torch.as_tensor(obs).reshape(1, -1))
    latent = (
        mu
        if z is None
        else mu + log_std.exp() * scale * torch.as_tensor(z, dtype=mu.dtype)
    )
    unit = latent.tanh()
    submitted = actor.unscale_action(unit.detach().numpy()[0])
    logp = None
    if density:
        assert scale == 1 and z is not None
        dist = actor.action_dist.proba_distribution(mu, log_std)
        logp = float(dist.log_prob(unit, gaussian_actions=latent).item())
    return submitted, logp


def write(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, sort_keys=True, allow_nan=False)
        f.write("\n")


def append(stream, obj):
    stream.write(json.dumps(obj, sort_keys=True, allow_nan=False) + "\n")
    stream.flush()
