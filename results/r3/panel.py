"""Deterministic inference from verified C1 and terminal demonstration-init weights."""

import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import zipfile

import torch
from stable_baselines3.sac.policies import Actor, SACPolicy
from stable_baselines3.common.torch_layers import FlattenExtractor
from football_rl.ppo_actions import TransformedPolicy
from football_rl.evaluation import greedy, positioning_keeper, stationary
from football_rl.env import FootballEnv

ROOT = Path(__file__).resolve().parents[2]
REG = json.loads((ROOT / "configs/r3.json").read_text())
PITCH = json.loads((ROOT / "configs/m3_official.json").read_text())
sha = lambda b: hashlib.sha256(b).hexdigest()


def load(study, cfg):
    env = FootballEnv(cfg)  # spaces only
    obs, act = env.observation_space, env.action_space
    networks, extra = {}, {}
    if study == "a":
        home = Path(os.environ["R3_M3_MODELS"])
        for label, item in REG["a"]["actors"].items():
            algo = label.split("-")[0]
            data = (home / label / item["checkpoint"]).read_bytes()
            assert sha(data) == item["checkpoint_sha256"]
            with zipfile.ZipFile(io.BytesIO(data)) as z:

                def member(key):
                    return torch.load(
                        io.BytesIO(z.read(key)), map_location="cpu", weights_only=True
                    )

                policy = (TransformedPolicy if algo == "ppo" else SACPolicy)(
                    obs,
                    act,
                    lambda _: 0.0,
                    optimizer_class=lambda *a, **kw: None,
                    **PITCH[algo]["policy_kwargs"],
                )
                policy.load_state_dict(member("policy.pth"), strict=True)
                extra[label] = (
                    []
                    if algo == "ppo"
                    else [member("pytorch_variables.pth")["log_ent_coef"]]
                )
                networks[label] = policy.requires_grad_(False).eval()
    else:
        b = REG["b"]
        data = subprocess.check_output(
            [
                "git",
                "show",
                b["archive_commit"]
                + ":results/m3_failure_modes/demo_init_scientific/native_evidence.zip",
            ],
            cwd=ROOT,
        )
        assert sha(data) == b["archive_sha256"]
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for item in b["actors"]:
                label = f"{item['seed']}/{item['arm']}"
                data = z.read(label + "/actor-102400.pt")
                assert (
                    sha(data)
                    == item["sha256"]
                    == json.loads(z.read(label + "/checkpoint-102400.json"))[
                        "actor_file_sha256"
                    ]
                )
                enc = FlattenExtractor(obs)
                policy = Actor(
                    obs,
                    act,
                    PITCH["sac"]["policy_kwargs"]["net_arch"],
                    enc,
                    enc.features_dim,
                )
                policy.load_state_dict(
                    torch.load(io.BytesIO(data), map_location="cpu", weights_only=True),
                    strict=True,
                )
                networks[label] = policy.requires_grad_(False).eval()

    def identities():
        return {
            k: sha(
                b"".join(
                    t.detach().numpy().tobytes()
                    for t in [*v.state_dict().values(), *extra.get(k, [])]
                )
            )
            for k, v in networks.items()
        }

    expected = (
        {k: v["reloaded_parameters_sha256"] for k, v in REG["a"]["actors"].items()}
        if study == "a"
        else json.loads(
            subprocess.check_output(
                [
                    "git",
                    "show",
                    "fa18e7ff2fe824aafb62e490f6ce61a20930882e:results/learned_shot_accuracy/empirical/complete.json",
                ],
                cwd=ROOT,
            )
        )["immutable_weights"]
    )
    assert identities() == expected
    policies = {
        k: (lambda obs, model=v: model.predict(obs, deterministic=True)[0])
        for k, v in networks.items()
    }
    policies["rush"] = positioning_keeper(cfg, "rush")
    if study == "a":
        policies["greedy"] = greedy(cfg)
    else:
        policies.update(angle=positioning_keeper(cfg, "angle"), no_contact=stationary)
    return policies, identities
