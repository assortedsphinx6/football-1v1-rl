"""Run one authorized Sandbox A cell from initialization into a fresh directory."""

import argparse
import csv
import gzip
import json
from importlib.metadata import version
from pathlib import Path
import platform
from tempfile import mkdtemp

import numpy as np
import torch
from stable_baselines3 import PPO

from .config import PitchConfig
from .diagnostic_runs import digest
from .evaluation import summarize
from .ppo_actions import BoundedMeanPolicy, TransformedPolicy, TransformedPPO
from .reward_sandbox import RewardTrace
from .terminal_reward import TerminalDistanceReward
from .training import train_run


class ActionAudit(RewardTrace):
    """Re-score the actual, unshuffled rollout before the first optimizer step."""

    def __init__(self, distance):
        super().__init__(shaped=False, terminal_distance_reward=distance)
        self.max_ratio_error = 0.0

    def _on_step(self):
        super()._on_step()
        info = self.locals["infos"][0]
        if info["outcome"] != "ongoing":
            self.last["terminal_distance"] = info.get("terminal_distance")
        return True

    def _on_rollout_end(self):
        super()._on_rollout_end()
        if not isinstance(self.model, PPO):
            return
        buf = self.model.rollout_buffer
        obs = torch.as_tensor(buf.observations[:, 0], device=self.model.device)
        actions = torch.as_tensor(buf.actions[:, 0], device=self.model.device)
        if isinstance(self.model.policy, TransformedPolicy):
            u = torch.as_tensor(buf.latents[:, 0], device=self.model.device)
            torch.testing.assert_close(actions, u.tanh(), rtol=0, atol=0)
            actions = torch.cat((actions, u), dim=-1)
        with torch.no_grad():
            _, logp, _ = self.model.policy.evaluate_actions(obs, actions)
        ratio = np.exp(logp.cpu().numpy() - buf.log_probs[:, 0])
        error = float(np.max(np.abs(ratio - 1)))
        assert np.isfinite(error) and error < 0.0001, error
        self.max_ratio_error = max(self.max_ratio_error, error)

    def _on_training_end(self):
        super()._on_training_end()
        if isinstance(self.model, PPO):
            self.intervals[-1]["max_preupdate_ratio_error"] = self.max_ratio_error
            self.max_ratio_error = 0.0


def run(root, variant, reward, seed):
    root = Path(root).resolve()
    plan_path = root / "configs/m2_action_sandbox.json"
    plan = json.loads(plan_path.read_text())
    if reward not in plan["new_runs"][variant]:
        raise ValueError("This control uses an archived checkpoint")
    base_path = root / plan["base_config"]
    base = json.loads(base_path.read_text())
    seed_pair = next(pair for pair in plan["seeds"] if pair[0] == seed)
    config = dict(
        base,
        config_id=f"{plan['config_id']}-{variant}-{reward}",
        policy_seed=seed,
        scenario_stream_seed=seed_pair[1],
        extended_steps=plan["steps"],
    )
    return run_cell(
        root, plan_path, plan, config, variant, reward, ActionAudit(reward == "distance")
    )


def run_cell(root, plan_path, plan, config, variant, reward, audit):
    """Train and archive one resolved action or optimization sandbox cell."""
    base_path = root / plan["base_config"]
    seed = config["policy_seed"]
    alg = "sac" if variant == "sac" else "ppo"
    policy = {"a1": BoundedMeanPolicy, "a2": TransformedPolicy}.get(
        variant, config["policy"]
    )
    distance = reward == "distance"
    parent = root / "artifacts" / plan["config_id"]
    parent.mkdir(exist_ok=True, parents=True)
    label = config["config_id"].removeprefix(plan["config_id"] + "-")
    directory = Path(mkdtemp(dir=parent, prefix=f"{label}-{seed}-"))
    print(directory, flush=True)
    torch.set_num_threads(config["torch_threads"])
    source_hashes = {
        p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))
    }
    r, rows = train_run(
        dict(config, policy=policy),
        PitchConfig(**config["pitch"]),
        alg,
        "extended",
        directory,
        trace=audit,
        algorithm_class=TransformedPPO if variant == "a2" else None,
        training_wrapper=TerminalDistanceReward if distance else None,
    )
    r.update(
        training=summarize(audit.episodes),
        buffer_audit=audit.intervals,
        first_training_interception=next(
            (
                x["transitions"]
                for x in audit.episodes
                if x["outcome"] == "interception"
            ),
            None,
        ),
    )
    stem = r["run_id"]
    path = directory / (stem + "-episodes.csv.gz")
    fields = [
        "run_id",
        "bank",
        "transitions",
        "scenario_id",
        "opponent_id",
        "steps",
        "outcome",
        "shot",
        "base_reward",
        "training_reward",
        "training_return",
        "discounted_base",
        "discounted_training",
        "terminal_distance",
    ]
    with gzip.open(path, "xt", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=fields, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    record = dict(
        variant=variant,
        reward=reward,
        config=config,
        policy_class=policy if isinstance(policy, str) else policy.__name__,
        result=r,
        artifact_directory=str(directory.relative_to(root)),
        episodes=path.name,
        episodes_sha256=digest(path),
        plan_sha256=digest(plan_path),
        base_config_sha256=digest(base_path),
        reviewed_commit=plan["reviewed_commit"],
        python=platform.python_version(),
        platform=platform.platform(),
        versions={
            k: version(k) for k in ("stable-baselines3", "gymnasium", "torch", "numpy")
        },
        source_sha256=source_hashes,
    )
    (directory / (stem + ".json")).write_text(
        json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n"
    )
    print(stem, r["curve"][-1]["development"]["all"], flush=True)
    return directory


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("variant", choices=["a0", "a1", "a2", "sac"])
    p.add_argument("reward", choices=["sparse", "distance"])
    p.add_argument("seed", type=int, choices=[17, 23])
    args = p.parse_args()
    run(Path.cwd(), args.variant, args.reward, args.seed)
