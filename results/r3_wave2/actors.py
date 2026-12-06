"""The accepted C1 native deterministic checkpoint loader (4c8f215)."""

from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile
import torch
from stable_baselines3.sac.policies import SACPolicy
from football_rl.ppo_actions import TransformedPolicy
from football_rl.env import FootballEnv
from football_rl.evaluation import greedy, positioning_keeper
from plan import CFG, ROOT


def load():
    env = FootballEnv()
    pitch = json.loads((ROOT / "configs/m3_official.json").read_bytes())
    policies = dict(
        greedy=greedy(env.config),
        rush=positioning_keeper(env.config, "rush"),
        angle=positioning_keeper(env.config, "angle"),
    )
    tensors = {}
    for k, item in CFG["actors"].items():
        algo = k.split("-")[0]
        path = (
            ROOT.parent
            / "football-1v1-rl/artifacts/m3-official-v1/official-01"
            / k
            / item["checkpoint"]
        )
        data = path.read_bytes()
        assert sha256(data).hexdigest() == item["checkpoint_sha256"]
        with zipfile.ZipFile(io.BytesIO(data)) as z:

            def member(n):
                return torch.load(
                    io.BytesIO(z.read(n)), map_location="cpu", weights_only=True
                )

            model = (TransformedPolicy if algo == "ppo" else SACPolicy)(
                env.observation_space,
                env.action_space,
                lambda _: 0.0,
                optimizer_class=lambda *args, **kw: None,
                **pitch[algo]["policy_kwargs"],
            )
            model.load_state_dict(member("policy.pth"), strict=True)
            model.requires_grad_(False).set_training_mode(False)
            extra = (
                []
                if algo == "ppo"
                else [member("pytorch_variables.pth")["log_ent_coef"]]
            )
            tensors[k] = [*model.state_dict().values(), *extra]
            policies[k] = lambda obs, m=model: m.predict(obs, deterministic=True)[0]

    def identities():
        actual = {
            k: sha256(b"".join(v.detach().numpy().tobytes() for v in vals)).hexdigest()
            for k, vals in tensors.items()
        }
        assert actual == {
            k: v["reloaded_parameters_sha256"] for k, v in CFG["actors"].items()
        }
        return actual

    identities()
    return policies, identities
