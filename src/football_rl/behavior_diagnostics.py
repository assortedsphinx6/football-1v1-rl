"""Development-only telemetry for the final seed-17 policies. Run after diagnostic training."""

import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from stable_baselines3 import PPO
import torch

from .config import PitchConfig
from .diagnostic_runs import digest
from .env import FootballEnv
from .evaluation import greedy, stationary, summarize
from .opponents import BANKS
from .training import ALGORITHMS


def summarize_phase(records):
    """One row per executed transition, with physical velocity from displacement/time."""
    a, v, projection, gap, position = (np.asarray(x) for x in zip(*records))
    speed = np.linalg.norm(v, axis=1)
    return dict(
        n=len(a),
        action_mean=a.mean(0).tolist(),
        action_sd=a.std(0).tolist(),
        component_saturation=float((np.abs(a) >= 0.99).any(1).mean()),
        disk_limit=float((np.linalg.norm(a, axis=1) >= 1 - 1e-6).mean()),
        mean_velocity=v.mean(0).tolist(),
        mean_speed=float(speed.mean()),
        mean_toward_speed=float(projection.mean()),
        toward=float((projection > 0.02).mean()),
        away=float((projection < -0.02).mean()),
        ball_distance=float(gap.mean()),
        mean_position=position.mean(0).tolist(),
    )


def independent_seed(seed, scenario):
    return int(np.random.SeedSequence([seed, scenario]).generate_state(1)[0])


def profile(pitch, policy, gamma, trace_ids, *, noise_seeds=(None,)):
    """Seed CPU policy sampling per scenario/replicate and restore the caller's Torch RNG."""
    phases = {False: [], True: []}
    episodes, traces, replicates, release, terminal = [], {}, [], [], []
    env = FootballEnv(pitch, bank="development")
    with torch.random.fork_rng(devices=[]):
        for seed in noise_seeds:
            counts = []
            for sid in BANKS["development"]:
                if seed is not None:
                    torch.random.default_generator.manual_seed(
                        independent_seed(seed, sid)
                    )
                obs, _ = env.reset(options={"scenario_id": sid})
                keep_trace = seed is None and sid in trace_ids
                frames = []
                rear_wall = front_wall = side_wall = False
                approach_seconds = longest_approach = 0.0
                while True:
                    old = env.state
                    action = policy(obs)
                    if not env.action_space.contains(action):
                        raise ValueError("Policy submitted an invalid Box action")
                    obs, reward, term, trunc, info = env.step(action)
                    new = env.state
                    elapsed = new.time - old.time
                    velocity = (
                        (new.keeper - old.keeper) / elapsed if elapsed else np.zeros(2)
                    )
                    offset = old.ball - old.keeper
                    gap = np.linalg.norm(offset)
                    toward = float(velocity @ offset / gap) if gap else 0.0
                    phases[new.shot].append((action, velocity, toward, gap, new.keeper))
                    if new.shot and not old.shot:
                        release.append([*old.keeper, gap])
                    front_wall |= new.keeper[0] <= pitch.keeper_x_bounds[0] + 1e-8
                    rear_wall |= new.keeper[0] >= pitch.keeper_x_bounds[1] - 1e-8
                    side_wall |= abs(new.keeper[1]) >= pitch.half_width - 1e-8
                    if not new.shot:
                        approach_seconds = (
                            approach_seconds + elapsed if toward >= 1.0 else 0.0
                        )
                        longest_approach = max(longest_approach, approach_seconds)
                    if keep_trace:
                        frames.append(
                            [
                                old.time,
                                int(old.shot),
                                *old.keeper,
                                *old.attacker,
                                *old.ball,
                                *action,
                            ]
                        )
                    if term or trunc:
                        terminal.append(
                            [
                                *new.keeper,
                                info["keeper_distance"],
                                rear_wall,
                                front_wall,
                                side_wall,
                                longest_approach,
                            ]
                        )
                        episodes.append(info)
                        counts.append(info)
                        if keep_trace:
                            frames.append(
                                [
                                    new.time,
                                    int(new.shot),
                                    *new.keeper,
                                    *new.attacker,
                                    *new.ball,
                                    None,
                                    None,
                                ]
                            )
                            traces[str(sid)] = dict(
                                outcome=info["outcome"],
                                opponent=info["opponent_id"],
                                frames=[
                                    [
                                        round(float(x), 5) if x is not None else None
                                        for x in frame
                                    ]
                                    for frame in frames
                                ],
                            )
                        break
            replicates.append(dict(seed=seed, **summarize(counts)))
    rewards = np.array([r["base_reward"] for r in episodes])
    steps = np.array([r["steps"] for r in episodes])
    factors = gamma ** (steps - 1)
    terminal = np.asarray(terminal)
    return dict(
        outcomes=summarize(episodes),
        replicates=replicates,
        pre=summarize_phase(phases[False]) if phases[False] else None,
        flight=summarize_phase(phases[True]) if phases[True] else None,
        release_count=len(release),
        release_median=np.median(release, axis=0).tolist() if release else None,
        terminal_median=np.median(terminal[:, :3], axis=0).tolist(),
        ever_goal_side_wall=float(terminal[:, 3].mean()),
        ever_front_wall=float(terminal[:, 4].mean()),
        ever_sideline=float(terminal[:, 5].mean()),
        median_longest_approach_s=float(np.median(terminal[:, 6])),
        discounted_return=float((rewards * factors).mean()),
        mean_discount_by_outcome={
            out: float(factors[[r["outcome"] == out for r in episodes]].mean())
            for out in sorted({r["outcome"] for r in episodes})
        },
        traces=traces,
    )


def initial_predictions(model, pitch):
    """Use identical reset observations for all actions and both critics."""
    env = FootballEnv(pitch, bank="development")
    obs = np.array(
        [env.reset(options={"scenario_id": sid})[0] for sid in BANKS["development"]]
    )
    x = torch.as_tensor(obs)
    with torch.no_grad():
        if isinstance(model, PPO):
            values = model.policy.predict_values(x)
            return dict(
                mean_reset_value=float(values.mean()),
                sd_reset_value=float(values.std(unbiased=False)),
            )
        actor = model.actor(x, deterministic=True)
        chase = torch.as_tensor(np.array([greedy(pitch)(o) for o in obs]))
        out = {}
        for name, action in (
            ("actor", actor),
            ("greedy", chase),
            ("zero", torch.zeros_like(actor)),
        ):
            q1, q2 = model.critic(x, action)
            out[name] = [float(q1.mean()), float(q2.mean())]
        return out


def profile_checkpoint(root, manifest, run, pitch, plan):
    path = root / manifest["artifact_directory"] / run["checkpoint"]
    if digest(path) != run["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint hash mismatch: {path.name}")
    model = ALGORITHMS[run["algorithm"]].load(path, device="cpu")
    assert model.num_timesteps == run["actual_transitions"]
    results = {}
    for mode, seeds in (
        ("deterministic", [None]),
        ("stochastic", plan["stochastic_eval_seeds"]),
    ):
        results[mode] = profile(
            pitch,
            lambda obs: model.predict(obs, deterministic=mode == "deterministic")[0],
            model.gamma,
            plan["trajectory_ids"],
            noise_seeds=seeds,
        )
    assert (
        results["deterministic"]["outcomes"] == run["curve"][-1]["development"]["all"]
    )
    results.update(
        checkpoint_sha256=run["checkpoint_sha256"],
        run_id=run["run_id"],
        predictions=initial_predictions(model, pitch),
    )
    return results


def analyze(root, extended_directory=None):
    root = Path(root).resolve()
    plan = json.loads((root / "configs/m2_diagnostics.json").read_text())
    reviewed = json.loads((root / "results/m2_readiness.json").read_text())
    config = reviewed["config"]
    torch.set_num_threads(config["torch_threads"])
    pitch = PitchConfig(**config["pitch"])
    parent = root / "artifacts" / plan["config_id"]
    parent.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="behavior-", dir=parent))
    report = dict(
        config_id=plan["config_id"],
        source_sha256=digest(Path(__file__)),
        policies={},
        baselines={},
    )
    for name, policy in (("stationary", stationary), ("greedy", greedy(pitch))):
        result = profile(pitch, policy, config["ppo"]["gamma"], plan["trajectory_ids"])
        assert result["outcomes"] == reviewed["baselines"][name]["all"]
        report["baselines"][name] = result
    sources = [(reviewed, "pilot")]
    if extended_directory is not None:
        sources.append(
            (
                json.loads(
                    (Path(extended_directory) / "m2_diagnostic_runs.json").read_text()
                ),
                "extended",
            )
        )
    for manifest, stage in sources:
        for run in manifest["runs"]:
            if run["stage"] == stage:
                key = f"{stage}_{run['algorithm']}"
                report["policies"][key] = profile_checkpoint(
                    root, manifest, run, pitch, plan
                )
    (directory / "m2_diagnostic_behavior.json").write_text(
        json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n"
    )
    print(directory, flush=True)
    return directory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extended-directory", type=Path)
    analyze(Path.cwd(), parser.parse_args().extended_directory)
