"""Frozen C2 endpoint tensor loader and verifier, central register 1dc8913."""
import hashlib
import io
import json
from pathlib import Path
import zipfile
import torch

ROOT=Path(__file__).resolve().parents[3]
def read(path): return json.loads(path.read_bytes())
def require(ok, msg):
    if not ok: raise ValueError(msg)

def verified_state_hash(policy, extra, expected):
    import torch
    with torch.inference_mode():
        digest = hashlib.sha256()
        for tensor in (*policy.state_dict().values(), *extra):
            value = tensor.detach()
            require(torch.isfinite(value).all(), "nonfinite model")
            digest.update(value.numpy().tobytes())
        actual = digest.hexdigest()
        require(actual == expected, "frozen learner identity")
        return actual


def model(name, cfg, obs_space, action_space, archive):
    from football_rl.ppo_actions import TransformedPolicy
    from stable_baselines3.sac.policies import SACPolicy
    algo = name.split("-")[0]
    record = read(ROOT/"results/m3_official"/name/"run.json")
    with zipfile.ZipFile(archive) as z:
        def tensors(key):
            return torch.load(io.BytesIO(z.read(key)),map_location="cpu",weights_only=True)
        weights = tensors("policy.pth")
        temp = [] if algo=="ppo" else [tensors("pytorch_variables.pth")["log_ent_coef"]]
    policy = (TransformedPolicy if algo=="ppo" else SACPolicy)(
        obs_space,action_space,lambda _:0.,optimizer_class=lambda *args,**kwargs:None,**cfg[algo]["policy_kwargs"])
    expected = policy.state_dict()
    require(expected.keys()==weights.keys() and all(v.shape==expected[k].shape and v.dtype==expected[k].dtype
                                                   for k,v in weights.items()),"tensor schema")
    policy.load_state_dict(weights,strict=True)
    policy.set_training_mode(False)
    policy.requires_grad_(False)
    def state_hash():
        return verified_state_hash(policy, temp, record["reloaded_parameters_sha256"])
    return policy,state_hash
