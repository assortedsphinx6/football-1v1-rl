"""Inference-only final-checkpoint profiles for the PPO action and terminal-reward study."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .behavior_diagnostics import profile_checkpoint
from .config import PitchConfig
from .diagnostic_runs import digest
from .env import FootballEnv
from .evaluation import rollout, summarize
from .opponents import BANKS
from .ppo_actions import BoundedMeanPolicy, TransformedPPO
from .terminal_reward import distance_reward, terminal_distance
from .training import ALGORITHMS


def actor_parameters(model, x, variant):
    if variant == "sac":
        mu, log_std, _ = model.actor.get_action_dist_params(x)
        return mu, mu, log_std.exp()
    policy = model.policy
    features = policy.extract_features(x)
    raw = policy.action_net(policy.mlp_extractor.forward_actor(features))
    mu = raw.tanh() if isinstance(policy, BoundedMeanPolicy) else raw
    return raw, mu, policy.log_std.exp().expand_as(mu)


def axis_stats(values):
    v = np.asarray(values, dtype=np.float64).reshape(-1, 2)
    return dict(
        mean=v.mean(0).tolist(),
        sd=v.std(0).tolist(),
        quantiles=np.quantile(v, [0, 0.05, 0.5, 0.95, 1], axis=0).tolist(),
    )


def action_probe(model, observations, scenario_ids, variant, plan):
    """Compare fixed reset observations and all pre-release decision observations."""
    x = torch.as_tensor(np.asarray(observations), dtype=torch.float32)
    x.requires_grad_(True)
    raw, mu, sigma = actor_parameters(model, x, variant)
    squashed = variant in ("a2", "sac")
    submitted = mu.tanh() if squashed else mu.clamp(-1, 1)
    eff = submitted / submitted.norm(dim=1, keepdim=True).clamp_min(1)
    grads = {}
    for name, target in (("raw_head", raw), ("effective_command", eff)):
        jac = torch.stack(
            [
                torch.autograd.grad(target[:, j].sum(), x, retain_graph=True)[0]
                for j in range(2)
            ],
            dim=1,
        )
        grads[name] = {}
        for field, derivative, scale in (
            ("keeper_x", jac[:, :, 4], 25),
            ("keeper_y", jac[:, :, 5], 12),
            ("ball_x", jac[:, :, 8], 25),
            ("ball_y", jac[:, :, 9], 12),
            ("attacker_and_ball_x", jac[:, :, 0] + jac[:, :, 8], 25),
            ("attacker_and_ball_y", jac[:, :, 1] + jac[:, :, 9], 12),
        ):
            grads[name][field] = float((derivative.norm(dim=1) / scale).mean())
    mu, sigma, raw, det, effective = [
        v.detach().numpy() for v in (mu, sigma, raw, submitted, eff)
    ]
    rng = np.random.default_rng(plan["action_probe_seed"])
    latent = mu[:, None, :] + sigma[:, None, :] * rng.standard_normal(
        (len(mu), plan["samples_per_observation"], 2)
    )
    box = np.tanh(latent) if squashed else np.clip(latent, -1, 1)
    commands = box / np.maximum(1, np.linalg.norm(box, axis=-1, keepdims=True))
    sid = np.asarray(scenario_ids)
    per_scenario = np.array(
        [effective[sid == i].mean(0, dtype=np.float64) for i in np.unique(sid)]
    )
    return dict(
        n=len(mu),
        raw_head=axis_stats(raw),
        gaussian_mean=axis_stats(mu),
        sigma=axis_stats(sigma),
        mean_outside_by_dim=(np.abs(mu) > 1).mean(0).tolist(),
        mean_outside_component=float((np.abs(mu) > 1).mean()),
        mean_outside_any=float((np.abs(mu) > 1).any(1).mean()),
        latent_sample=axis_stats(latent),
        latent_outside_any=float((np.abs(latent) > 1).any(2).mean()),
        sample_box_clip_any=(
            0.0 if squashed else float((np.abs(latent) > 1).any(2).mean())
        ),
        sample_box=axis_stats(box),
        sample_saturated_any=float((np.abs(box) >= 0.99).any(2).mean()),
        sample_effective=axis_stats(commands),
        sample_disk_projection=float((np.linalg.norm(box, axis=2) > 1).mean()),
        deterministic_box=axis_stats(det),
        deterministic_effective=axis_stats(effective),
        deterministic_saturation=float((np.abs(det) >= 0.99).any(1).mean()),
        between_scenario_effective_sd=per_scenario.std(0).tolist(),
        sensitivity_per_m=grads,
    )


def describe_endpoints(rows):
    groups = {}
    for outcome in sorted({r["outcome"] for r in rows}):
        group = [r for r in rows if r["outcome"] == outcome]
        rewards = np.array([r["distance_reward"] for r in group])
        groups[outcome] = dict(
            n=len(group),
            mean_distance=float(np.mean([r["distance"] for r in group])),
            mean_reward=float(rewards.mean()),
            positive=int((rewards > 0).sum()),
            quantiles=np.quantile(rewards, [0, 0.25, 0.5, 0.75, 1]).tolist(),
        )
    goals = np.array([r["distance_reward"] for r in rows if r["outcome"] == "goal"])
    successes = np.sort([r["distance_reward"] for r in rows if r["base_reward"] == 1])
    return dict(
        by_outcome=groups,
        mean_distance_reward=float(np.mean([r["distance_reward"] for r in rows])),
        mean_discounted_distance_reward=float(
            np.mean([r["distance_reward"] * 0.99 ** (r["steps"] - 1) for r in rows])
        ),
        close_goal_wins=int(np.searchsorted(successes, goals, side="left").sum()),
        goal_success_pairs=len(goals) * len(successes),
    )


def analyze(root, manifest, result, variant, condition, seed):
    plan = json.loads((root / "configs/m2_action_sandbox.json").read_text())
    base = json.loads((root / plan["base_config"]).read_text())
    protocol = json.loads((root / plan["profile_config"]).read_text())
    pitch = PitchConfig(**base["pitch"])
    torch.set_num_threads(base["torch_threads"])
    checkpoint = root / manifest["artifact_directory"] / result["checkpoint"]
    assert digest(checkpoint) == result["checkpoint_sha256"]
    cls = TransformedPPO if variant == "a2" else ALGORITHMS[result["algorithm"]]
    model = cls.load(checkpoint, device="cpu")
    assert (
        model.seed == seed
        and model.num_timesteps == plan["steps"]
        and model.gamma == 0.99
        and not model.use_sde
    )
    start = perf_counter()
    profile = profile_checkpoint(root, manifest, result, pitch, protocol)
    env = FootballEnv(pitch, bank="development")
    pre, pre_ids, reset, endpoints = [], [], [], []
    for sid in BANKS["development"]:

        def policy(obs):
            if obs[-1] == 0:
                reset.append(obs.copy())
            if not obs[-2]:
                pre.append(obs.copy())
                pre_ids.append(sid)
            return model.predict(obs, deterministic=True)[0]

        info = rollout(env, policy, sid).info
        dist = terminal_distance(env.state.ball, env.state.keeper)
        endpoints.append(
            dict(
                scenario_id=sid,
                outcome=info["outcome"],
                steps=info["steps"],
                shot=info["shot"],
                base_reward=info["base_reward"],
                distance=dist,
                distance_reward=(
                    0.0 if info["outcome"] == "truncated" else distance_reward(dist)
                ),
            )
        )
    assert summarize(endpoints) == result["curve"][-1]["development"]["all"]
    assert len(reset) == 100
    env.close()
    return dict(
        run_id=result["run_id"],
        variant=variant,
        reward=condition,
        seed=seed,
        checkpoint_sha256=digest(checkpoint),
        profile=profile,
        pre=action_probe(model, pre, pre_ids, variant, plan),
        reset=action_probe(model, reset, list(BANKS["development"]), variant, plan),
        endpoints=endpoints,
        reward_summary=describe_endpoints(endpoints),
        seconds=perf_counter() - start,
    )


def archived_controls(root):
    data = root / "results"
    previous = json.loads((data / "m2_diagnostic_runs.json").read_text())
    for method in ("ppo", "sac"):
        variant = "a0" if method == "ppo" else "sac"
        run = next(
            r
            for r in previous["runs"]
            if r["algorithm"] == method and r["stage"] == "extended"
        )
        yield previous, run, variant, "sparse", 17
        path = next((data / "m2_reward_sandbox").glob(f"*sparse*-{method}-*.json"))
        m = json.loads(path.read_text())
        yield m, m["result"], variant, "sparse", 23


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "manifest",
        nargs="?",
        type=Path,
        help="new run manifest, or omit for all four archived controls",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd()
    if args.manifest:
        m = json.loads(args.manifest.read_text())
        inputs = [
            (m, m["result"], m["variant"], m["reward"], m["config"]["policy_seed"])
        ]
    else:
        inputs = archived_controls(root)
    args.output.mkdir(parents=True, exist_ok=True)
    for entry in inputs:
        report = analyze(root, *entry)
        name = f"{report['variant']}-{report['reward']}-s{report['seed']}-profile.json"
        with (args.output / name).open("x") as f:
            json.dump(report, f, separators=(",", ":"), allow_nan=False)
            f.write("\n")
        print(name, flush=True)
