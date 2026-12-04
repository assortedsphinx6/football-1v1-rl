"""Bounded CPU readiness runs. From the repo root: python -m football_rl.training [--pilots]."""

import argparse
import csv
from contextlib import nullcontext
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import random
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
import torch

from .config import PitchConfig
from .env import FootballEnv
from .evaluation import (
    evaluate,
    greedy,
    positioning_keeper,
    random_keeper,
    stationary,
    summarize,
)
from .opponents import BANKS, TRAIN_OPPONENTS


ALGORITHMS = {"ppo": PPO, "sac": SAC}


def policy_summary(rows):
    return {
        "all": summarize(rows),
        **{
            name: summarize([r for r in rows if r["opponent_id"] == name])
            for name in TRAIN_OPPONENTS
        },
    }


def keeper_factories(pitch, random_seed):
    return {
        "stationary": lambda i: stationary,
        "random": lambda i: random_keeper(random_seed, i),
        "greedy": lambda i: greedy(pitch),
        "rush": lambda i: positioning_keeper(pitch, "rush"),
        "angle": lambda i: positioning_keeper(pitch, "angle"),
    }


def baseline_development(pitch, random_seed):
    factories = keeper_factories(pitch, random_seed)
    summary, episodes = {}, []
    for name, factory in factories.items():
        rows = evaluate(pitch, BANKS["development"], factory, bank="development")
        summary[name] = policy_summary(rows)
        episodes.extend(dict(run_id=name, transitions=0, **r) for r in rows)
    return summary, episodes


class TrainingTrace(BaseCallback):
    """Store terminal diagnostics and the last partial episode. Never feed info to a policy."""

    def __init__(self):
        super().__init__()
        self.episodes = []
        self.last = None

    def _on_step(self):
        info = self.locals["infos"][0]
        self.last = {
            k: info[k]
            for k in (
                "bank",
                "scenario_id",
                "opponent_id",
                "outcome",
                "steps",
                "base_reward",
                "shot",
            )
        }
        self.last["transitions"] = self.num_timesteps
        if self.last["outcome"] != "ongoing":
            self.episodes.append(self.last)
        return True


def bounded_prediction(model, obs):
    action, _ = model.predict(obs, deterministic=True)
    if not model.action_space.contains(action):
        raise ValueError(f"Invalid development action {action}")
    return action


def check_reload(original, restored, pitch):
    env = FootballEnv(pitch, bank="development")
    obs, _ = env.reset(options={"scenario_id": BANKS["development"].start})
    while True:
        action = bounded_prediction(restored, obs)
        np.testing.assert_array_equal(action, bounded_prediction(original, obs))
        obs, _, term, trunc, info = env.step(action)
        if term or trunc:
            return info["steps"]


def optimizer_counts(model):
    """Read actual Adam counters. SB3's PPO n_updates measures epochs, not optimizer steps."""
    if isinstance(model, PPO):
        optimizers = {"actor_value": model.policy.optimizer}
    else:
        optimizers = {
            "actor": model.actor.optimizer,
            "twin_critic": model.critic.optimizer,
            "temperature": model.ent_coef_optimizer,
        }
    return {
        name: max(int(s["step"].item()) for s in opt.state.values())
        for name, opt in optimizers.items()
    }


def load_checkpoint(algorithm, checkpoint, device):
    """SB3 reconstructs and seeds a model on load. Preserve the CPU worker RNGs."""
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            return algorithm.load(checkpoint, device=device)
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


def train_run(
    settings,
    pitch,
    algo,
    stage,
    directory,
    *,
    trace=None,
    training_wrapper=None,
    development_probe=None,
    algorithm_class=None,
    evaluation_context=None,
):
    budget = settings[f"{stage}_steps"]
    interval = settings["evaluation_interval"]
    if budget % interval or interval % settings["ppo"]["n_steps"]:
        raise ValueError(
            "Both budgets and evaluation points must align with PPO rollouts"
        )
    alg = algorithm_class or ALGORITHMS[algo]
    seed = settings["policy_seed"]
    run_id = f"{settings['config_id']}-{algo}-{stage}-s{seed}"
    checkpoint = directory / f"{run_id}.zip"
    env = FootballEnv(pitch, bank="train")
    if training_wrapper is not None:
        env = training_wrapper(env)
    model = alg(
        settings["policy"], env, device=settings["device"], seed=seed, **settings[algo]
    )
    # SB3 seeds its policy and action space at construction. Override ONLY the queued env seed.
    model.get_env().seed(settings["scenario_stream_seed"])
    if trace is None:
        trace = TrainingTrace()
    curve, rows = [], []
    train_seconds = eval_seconds = 0.0
    for steps in range(0, budget + 1, interval):
        diagnostics = {}
        if steps:
            start = perf_counter()
            model.learn(interval, reset_num_timesteps=False, callback=trace)
            train_seconds += perf_counter() - start
            diagnostics = {
                k.removeprefix("train/"): float(v)
                for k, v in model.logger.name_to_value.items()
                if k.startswith("train/")
            }
            if not all(np.isfinite(list(diagnostics.values()))) or not all(
                torch.isfinite(p).all() for p in model.policy.parameters()
            ):
                raise FloatingPointError(f"Nonfinite training diagnostic at {steps}")
        if model.num_timesteps != steps:
            raise RuntimeError("Unexpected actual interaction budget")
        with evaluation_context(model, steps) if evaluation_context else nullcontext():
            evaluated = model
            if steps == budget:
                model.save(checkpoint)
                evaluated = load_checkpoint(alg, checkpoint, settings["device"])
                assert evaluated.num_timesteps == steps
                matched = check_reload(model, evaluated, pitch)
            start = perf_counter()
            dev = evaluate(
                pitch,
                BANKS["development"],
                lambda i: lambda obs: bounded_prediction(evaluated, obs),
                bank="development",
            )
            elapsed = perf_counter() - start
        eval_seconds += elapsed
        curve.append(
            dict(
                transitions=steps,
                training_seconds=train_seconds,
                evaluation_seconds=elapsed,
                development=policy_summary(dev),
                diagnostics=diagnostics,
                optimizer_steps=optimizer_counts(model) if steps else {},
            )
        )
        if development_probe is not None:
            start = perf_counter()
            curve[-1]["behavior"] = development_probe(evaluated, steps)
            curve[-1]["behavior_seconds"] = perf_counter() - start
            assert curve[-1]["behavior"]["outcomes"] == curve[-1]["development"]["all"]
        rows.extend(dict(run_id=run_id, transitions=steps, **r) for r in dev)
    counts = optimizer_counts(model)
    assert all(n > 0 for n in counts.values())
    episodes = trace.episodes.copy()
    if trace.last["outcome"] == "ongoing":
        episodes.append(trace.last)
    assert sum(r["steps"] for r in episodes) == budget
    rows.extend(dict(run_id=run_id, **r) for r in episodes)
    model.get_env().close()
    return (
        dict(
            run_id=run_id,
            algorithm=algo,
            stage=stage,
            actual_transitions=budget,
            completed_episodes=len(trace.episodes),
            training_seconds=train_seconds,
            evaluation_seconds=eval_seconds,
            transitions_per_second=budget / train_seconds,
            optimizer_steps=counts,
            sb3_n_updates=model._n_updates,
            curve=curve,
            checkpoint=checkpoint.name,
            checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
            reload_equal_actions=matched,
        ),
        rows,
    )


def run_readiness(root, *, pilots=False):
    """Write a fresh artifact bundle, never replace tracked evidence or previous checkpoints."""
    root = Path(root).resolve()
    config_path = root / "configs/m2_readiness.json"
    settings = json.loads(config_path.read_text())
    pitch = PitchConfig(**settings["pitch"])
    parent = root / "artifacts" / settings["config_id"]
    parent.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="readiness-", dir=parent))
    torch.set_num_threads(settings["torch_threads"])
    baseline, records = baseline_development(pitch, settings["random_keeper_seed"])
    manifest = dict(
        config=settings,
        config_sha256=sha256(config_path.read_bytes()).hexdigest(),
        package_sha256={
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(__file__).parent.glob("*.py"))
        },
        python=platform.python_version(),
        platform=platform.platform(aliased=True),
        versions={
            k: version(k) for k in ("numpy", "torch", "gymnasium", "stable-baselines3")
        },
        banks={k: [v.start, v.stop] for k, v in BANKS.items()},
        artifact_directory=str(directory.relative_to(root)),
        baselines=baseline,
        runs=[],
    )
    for stage in (("smoke", "pilot") if pilots else ("smoke",)):
        for algo in ALGORITHMS:
            result, rows = train_run(settings, pitch, algo, stage, directory)
            manifest["runs"].append(result)
            records.extend(rows)
    columns = [
        "config_id",
        "run_id",
        "bank",
        "transitions",
        "scenario_id",
        "opponent_id",
        "outcome",
        "steps",
        "base_reward",
        "shot",
        "time",
        "event_fraction",
        "ball_x",
        "ball_y",
        "keeper_distance",
    ]
    with (directory / "m2_episodes.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(dict(config_id=settings["config_id"], **r) for r in records)
    (directory / "m2_readiness.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    )
    return directory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pilots", action="store_true", help="also run both 20,480-step pilots"
    )
    print(run_readiness(Path.cwd(), pilots=parser.parse_args().pilots))
