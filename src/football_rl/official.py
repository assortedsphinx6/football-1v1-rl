"""M3 execution from the repository root. No arguments prints the available modes."""

import argparse
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
import csv
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import pickle
import platform
import random
import subprocess
from time import perf_counter
import tomllib

import numpy as np
from stable_baselines3 import SAC
import torch

from .config import PitchConfig
from .diagnostic_runs import digest
from .env import REWARDS
from .evaluation import evaluate, summarize
from .opponents import BANKS, TRAIN_OPPONENTS, bank_opponent
from .ppo_actions import TransformedPPO, TransformedPolicy
from .training import (
    TrainingTrace,
    bounded_prediction,
    keeper_factories,
    load_checkpoint,
    optimizer_counts,
    train_run,
)

CONFIG = Path("configs/m3_official.json")
MODELS = {"ppo": TransformedPPO, "sac": SAC}


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_config(root):
    cfg = read_json(root / CONFIG)
    plan = read_json(root / "configs/m2_optimization_sandbox.json")
    base = read_json(root / plan["base_config"])
    b3 = plan["conditions"]["b3"]
    require(b3["variant"] == "a2" and plan["reward"] == "sparse", "Invalid B3 lineage")
    require(cfg["ppo"] == {**base["ppo"], **b3["ppo"], "use_sde": False}, "B3 recipe")
    require(cfg["sac"] == {**base["sac"], "use_sde": False}, "SAC recipe")
    require(
        cfg["pitch"] == base["pitch"] and cfg["reward"] == REWARDS, "Physics or reward"
    )
    require(
        cfg["banks"] == {k: [r.start, r.stop] for k, r in BANKS.items()},
        "Bank definitions",
    )
    require(cfg["config_id"] == "m3-official-v1", "Unknown configuration")
    require(
        cfg["preflight"]
        == dict(seed_pairs=[[907, 38199]], steps=4096, evaluation_interval=2048),
        "Invalid smoke configuration",
    )
    require(
        cfg["official"]
        == dict(
            seed_pairs=[[0, 38101], [1, 38102], [2, 38103]],
            steps=204800,
            evaluation_interval=20480,
        ),
        "Invalid official schedule",
    )
    require(
        cfg["fresh_initialization"]
        and cfg["deterministic_evaluation"]
        and cfg["device"] == "cpu"
        and cfg["torch_threads"] == 1,
        "Execution contract",
    )
    return cfg


def provenance(root):
    specs = tomllib.loads((root / "pyproject.toml").read_text())
    project = specs["project"]
    requirements = (
        specs["build-system"]["requires"]
        + project["dependencies"]
        + project["optional-dependencies"]["demo"]
    )
    versions = {}
    for req in requirements:
        package, expected = req.split("==")
        versions[package] = version(package)
        require(
            versions[package] == expected,
            f"{package} expected {expected}, found {versions[package]}",
        )
    require(platform.python_version_tuple()[:2] == ("3", "11"), "Requires Python 3.11")
    paths = [
        root / CONFIG,
        root / "pyproject.toml",
        *sorted((root / "src/football_rl").glob("*.py")),
    ]
    return dict(
        config_sha256=digest(root / CONFIG),
        versions=versions,
        python=platform.python_version(),
        platform=platform.platform(),
        git_commit=subprocess.check_output(
            ["git", "-C", root, "rev-parse", "HEAD"], text=True
        ).strip(),
        source_sha256={str(p.relative_to(root)): digest(p) for p in paths},
    )


def model_recipe(model):
    ppo = type(model) is TransformedPPO
    return dict(
        model=type(model).__name__,
        policy=type(model.policy).__name__,
        buffer=type(model.rollout_buffer if ppo else model.replay_buffer).__name__,
    )


def verify_model(model, cfg, algo, seed, steps):
    recipe = model_recipe(model)
    expected = dict(cfg["algorithms"][algo])
    if algo == "sac":
        expected["policy"] = SAC.policy_aliases[expected["policy"]].__name__
    require(
        recipe == expected and type(model) is MODELS[algo],
        "Unexpected learner, policy or buffer",
    )
    require(
        model.num_timesteps == steps
        and model.seed == seed
        and not model.use_sde
        and model.device.type == "cpu",
        "Model metadata mismatch",
    )
    return recipe


def learner_state(model):
    # Hash weights, target networks and the separately optimized SAC log temperature.
    weights = sha256()
    tensors = list(model.policy.state_dict().values())
    if isinstance(model, SAC):
        tensors.append(model.log_ent_coef)
    for tensor in tensors:
        value = tensor.detach().cpu().numpy()
        require(np.isfinite(value).all(), "Nonfinite learner state")
        weights.update(value.tobytes())
    return weights.hexdigest()


def rng_state(model):
    vec = model.get_env()
    env = vec.envs[0].unwrapped

    def gym_state(space):
        rng = space._np_random  # Avoid initializing a lazy Gym RNG during verification.
        return None if rng is None else rng.bit_generator.state

    states = dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state().numpy(),
        scenario=gym_state(env),
        action_space=gym_state(model.action_space),
        queued_seeds=vec._seeds,
    )
    return {
        k: sha256(pickle.dumps(v, protocol=5)).hexdigest() for k, v in states.items()
    }


class OfficialTrace(TrainingTrace):
    def __init__(self, cfg, algo, seed):
        super().__init__()
        self.cfg, self.algo, self.seed = cfg, algo, seed
        self.checks = []

    @contextmanager
    def evaluation_guard(self, model, steps):
        recipe = verify_model(model, self.cfg, self.algo, self.seed, steps)
        rng, weights = rng_state(model), learner_state(model)
        yield
        require(
            rng_state(model) == rng, "Development evaluation changed a training RNG"
        )
        require(
            learner_state(model) == weights,
            "Development evaluation changed learner parameters",
        )
        self.checks.append(
            dict(
                transitions=steps,
                recipe=recipe,
                unchanged_rng_sha256=rng,
                unchanged_parameters_sha256=weights,
            )
        )

    def _on_step(self):
        super()._on_step()
        step, row = self.locals, self.last
        done = bool(step["dones"][0])
        timeout = bool(step["infos"][0]["TimeLimit.truncated"])
        require(
            row["bank"] == "train"
            and row["opponent_id"] == bank_opponent("train", row["scenario_id"]),
            "Invalid training scenario",
        )
        require(
            done == (row["outcome"] != "ongoing")
            and timeout == (row["outcome"] == "truncated"),
            "Invalid terminal flags",
        )
        require(
            step["rewards"][0] == row["base_reward"] == REWARDS[row["outcome"]],
            "Invalid sparse reward",
        )
        action = step["actions"][0]
        require(
            self.model.action_space.contains(action), "Nonfinite or unbounded action"
        )
        row.update(terminated=done and not timeout, truncated=timeout)
        return True


def write_ledger(path, rows):
    fields = dict.fromkeys(key for row in rows for key in row)
    fields.update(terminated=None, truncated=None)
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            outcome = row["outcome"]
            writer.writerow(
                dict(
                    row,
                    terminated=outcome not in ("ongoing", "truncated"),
                    truncated=outcome == "truncated",
                )
            )


def train_cell(cfg, stage, algo, seed, stream, directory):
    directory.mkdir()
    spec = cfg[stage]
    settings = dict(
        deepcopy(cfg),
        policy_seed=seed,
        scenario_stream_seed=stream,
        policy=TransformedPolicy if algo == "ppo" else "MlpPolicy",
        evaluation_interval=spec["evaluation_interval"],
    )
    settings[f"{stage}_steps"] = spec["steps"]
    trace = OfficialTrace(cfg, algo, seed)
    result, rows = train_run(
        settings,
        PitchConfig(**cfg["pitch"]),
        algo,
        stage,
        directory,
        trace=trace,
        algorithm_class=MODELS[algo],
        evaluation_context=trace.evaluation_guard,
    )
    train = [r for r in rows if r["bank"] == "train"]
    ids = [r["scenario_id"] for r in train]
    population = BANKS["train"]
    expected_ids = np.random.default_rng(stream).integers(
        population.start, population.stop, len(ids)
    )
    np.testing.assert_array_equal(ids, expected_ids)
    np.testing.assert_array_equal(
        np.cumsum([r["steps"] for r in train]), [r["transitions"] for r in train]
    )
    require(
        train[-1]["transitions"] == spec["steps"],
        "Training ledger does not reach endpoint",
    )
    for point in result["curve"]:
        dev = [
            r
            for r in rows
            if r["bank"] == "development" and r["transitions"] == point["transitions"]
        ]
        require(
            [r["scenario_id"] for r in dev] == list(BANKS["development"]),
            "Development bank mismatch",
        )
        require(
            all(
                r["opponent_id"] == bank_opponent("development", r["scenario_id"])
                for r in dev
            ),
            "Development opponent mismatch",
        )
    require(all(r["bank"] in ("train", "development") for r in rows), "Unexpected bank")
    restored = load_checkpoint(MODELS[algo], directory / result["checkpoint"], "cpu")
    restored_recipe = verify_model(restored, cfg, algo, seed, spec["steps"])
    restored_hash = learner_state(restored)
    require(
        restored_hash == trace.checks[-1]["unchanged_parameters_sha256"]
        and optimizer_counts(restored) == result["optimizer_steps"],
        "Checkpoint state mismatch",
    )
    ledger = directory / "episodes.csv"
    write_ledger(ledger, rows)
    result.update(
        reloaded_recipe=restored_recipe,
        reloaded_parameters_sha256=restored_hash,
        reloaded_optimizer_steps=optimizer_counts(restored),
        policy_seed=seed,
        scenario_stream_seed=stream,
        audit=trace.checks,
        training_outcomes=dict(Counter(r["outcome"] for r in train)),
        repeated_training_ids={k: n for k, n in Counter(ids).items() if n > 1},
        ledger=ledger.name,
        ledger_sha256=digest(ledger),
    )
    write_json(directory / "run.json", result)
    return ids


def train_set(root, cfg, stage, directory):
    # Exclusive paths preserve completed and partially written attempts.
    source = provenance(root)
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "configuration.json", cfg)
    write_json(directory / "provenance.json", source)
    torch.set_num_threads(cfg["torch_threads"])
    streams, entries, overlaps = {}, {}, []
    for seed, stream in cfg[stage]["seed_pairs"]:
        for algo in MODELS:
            name = f"{algo}-s{seed}"
            ids = train_cell(cfg, stage, algo, seed, stream, directory / name)
            for previous, (previous_stream, previous_ids) in streams.items():
                paired = stream == previous_stream
                common = set(ids).intersection(previous_ids)
                if paired:
                    length = min(len(ids), len(previous_ids))
                    require(
                        ids[:length] == previous_ids[:length],
                        "Paired scenario stream diverged",
                    )
                overlaps.append(
                    dict(
                        runs=[previous, name],
                        paired=paired,
                        shared_unique_ids=len(common),
                        unexpected_shared_ids=[] if paired else sorted(common),
                    )
                )
            streams[name] = stream, ids
            entries[name] = digest(directory / name / "run.json")
    # A partial/failed set never gets a freeze manifest.
    write_json(
        directory / "set.json",
        dict(
            stage=stage,
            config_id=cfg["config_id"],
            config_sha256=source["config_sha256"],
            provenance_sha256=digest(directory / "provenance.json"),
            runs=entries,
            training_overlaps=overlaps,
        ),
    )


def frozen_models(root, cfg, directory):
    """Validate all six manifests, files and learner identities before opening any final bank."""
    index = read_json(directory / "set.json")
    current = provenance(root)
    source_path = directory / "provenance.json"
    require(
        index["stage"] == "official"
        and index["config_id"] == cfg["config_id"]
        and index["config_sha256"] == current["config_sha256"]
        and read_json(directory / "configuration.json") == cfg,
        "Expected frozen official configuration",
    )
    require(
        index["provenance_sha256"] == digest(source_path), "Provenance hash mismatch"
    )
    source = read_json(source_path)
    require(
        all(source[k] == current[k] for k in ("source_sha256", "versions", "python")),
        "Frozen sources or dependencies differ",
    )
    expected = {
        f"{algo}-s{seed}"
        for seed, _ in cfg["official"]["seed_pairs"]
        for algo in MODELS
    }
    require(set(index["runs"]) == expected, "Complete six-checkpoint set required")
    models = {}
    budget = cfg["official"]["steps"]
    for seed, stream in cfg["official"]["seed_pairs"]:
        for algo, cls in MODELS.items():
            name = f"{algo}-s{seed}"
            path = directory / name / "run.json"
            require(digest(path) == index["runs"][name], "Run manifest hash mismatch")
            run = read_json(path)
            run_id = f"{cfg['config_id']}-{algo}-official-s{seed}"
            require(
                (
                    run["run_id"],
                    run["stage"],
                    run["algorithm"],
                    run["policy_seed"],
                    run["scenario_stream_seed"],
                    run["actual_transitions"],
                    run["checkpoint"],
                )
                == (run_id, "official", algo, seed, stream, budget, run_id + ".zip"),
                "Invalid run identity",
            )
            checkpoint = path.parent / run["checkpoint"]
            require(
                digest(checkpoint) == run["checkpoint_sha256"]
                and digest(path.parent / "episodes.csv") == run["ledger_sha256"],
                "Artifact hash mismatch",
            )
            model = load_checkpoint(cls, checkpoint, "cpu")
            verify_model(model, cfg, algo, seed, budget)
            require(
                learner_state(model) == run["audit"][-1]["unchanged_parameters_sha256"]
                and optimizer_counts(model) == run["optimizer_steps"],
                "Frozen learner mismatch",
            )
            models[name] = model
    return models


def final_evaluation(root, cfg, frozen, directory, set_sha256):
    require(digest(frozen / "set.json") == set_sha256, "Frozen set digest mismatch")
    torch.set_num_threads(cfg["torch_threads"])
    models = frozen_models(root, cfg, frozen)
    pitch = PitchConfig(**cfg["pitch"])
    factories = keeper_factories(pitch, cfg["random_keeper_seed"])
    factories.update(
        {
            name: lambda sid, m=m: lambda obs: bounded_prediction(m, obs)
            for name, m in models.items()
        }
    )
    directory.mkdir(parents=True, exist_ok=False)
    rows, metrics = [], {}
    start = perf_counter()
    for name, factory in factories.items():
        records = []
        for bank in ("final_id", "held_out"):
            records.extend(evaluate(pitch, BANKS[bank], factory, bank=bank))
        metrics[name] = {
            label: summarize([r for r in records if r["opponent_id"] == label])
            for label in (*TRAIN_OPPONENTS, "adaptive")
        }
        iid = summarize([r for r in records if r["bank"] == "final_id"])
        adaptive = metrics[name]["adaptive"]["prevention"]
        metrics[name].update(
            iid=iid,
            generalization_gap_pp=(
                100 * (iid["prevention"] - adaptive)
                if iid["prevention"] is not None and adaptive is not None
                else None
            ),
        )
        rows.extend(dict(policy=name, **r) for r in records)
    ledger = directory / "episodes.csv"
    write_ledger(ledger, rows)
    write_json(
        directory / "evaluation.json",
        dict(
            frozen_set_sha256=digest(frozen / "set.json"),
            evaluation_seconds=perf_counter() - start,
            metrics=metrics,
            ledger_sha256=digest(ledger),
        ),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode")
    for name in ("preflight", "official", "final"):
        cmd = modes.add_parser(name)
        cmd.add_argument(
            "--output", type=Path, required=True, help="New artifact directory"
        )
        if name == "final":
            cmd.add_argument(
                "--set-sha256", required=True, help="SHA-256 of the reviewed set.json"
            )
            cmd.add_argument(
                "--frozen-set",
                type=Path,
                required=True,
                help="Completed official artifact directory",
            )
    args = parser.parse_args(argv)
    if args.mode is None:
        parser.print_help()
        return
    root = Path.cwd()
    cfg = checked_config(root)
    if args.mode == "final":
        final_evaluation(root, cfg, args.frozen_set, args.output, args.set_sha256)
    else:
        train_set(root, cfg, args.mode, args.output)


if __name__ == "__main__":
    main()
