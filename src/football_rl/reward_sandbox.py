"""Explicit opt-in paired M2 development run. Outputs go to a fresh local directory."""

import argparse
import csv
import gzip
from importlib.metadata import version
import json
from pathlib import Path
import platform
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
import torch

from .behavior_diagnostics import profile, profile_checkpoint
from .config import PitchConfig
from .diagnostic_runs import BufferAudit, digest
from .evaluation import summarize
from .opponents import BANKS
from .shaping import PotentialReward
from .training import ALGORITHMS, bounded_prediction, train_run


class RewardTrace(BufferAudit):
    """Keep the two reward channels, including partial episodes across learn() calls."""

    def __init__(self, *, shaped, terminal_distance_reward=False):
        super().__init__(
            shaped=shaped, terminal_distance_reward=terminal_distance_reward
        )
        self.base = []
        self.training_rewards = []
        self.window_end = {}

    def _on_step(self):
        super()._on_step()
        info = self.locals["infos"][0]
        steps = info["steps"]
        if steps == 1:
            self.discounted_base = self.discounted_training = self.training_sum = 0.0
            self.phi_start = info.get("phi_current", 0.0)
        base = info["base_reward"]
        reward = float(self.locals["rewards"][0])
        gamma = self.model.gamma
        self.base.append(base)
        self.training_rewards.append(reward)
        self.discounted_base += gamma ** (steps - 1) * base
        self.discounted_training += gamma ** (steps - 1) * reward
        self.training_sum += reward
        self.last.update(
            training_reward=reward,
            training_return=self.training_sum,
            discounted_base=self.discounted_base,
            discounted_training=self.discounted_training,
        )
        if self.shaped:
            end = info["phi_next"]
            self.last.update(phi_start=self.phi_start, phi_end=end)
            assert (
                abs(
                    self.discounted_training
                    - self.discounted_base
                    + self.phi_start
                    - gamma**steps * end
                )
                < 1e-6
            )
        return True

    def _on_training_end(self):
        super()._on_training_end()
        self.window_end[self.num_timesteps] = self.last.copy()


def verify_prefix(root, result, rows, snapshot):
    """Match every archived episode field (including the open tail) and optimizer probe."""
    archive = json.loads((root / "results/m2_diagnostic_runs.json").read_text())
    old = next(
        r
        for r in archive["runs"]
        if r["algorithm"] == result["algorithm"]
        and r["stage"] == "repeat"
        and r["policy_seed"] == result["policy_seed"]
    )
    n = old["actual_transitions"]
    for archived, new in zip(old["curve"], result["curve"], strict=False):
        for key in ("transitions", "development", "diagnostics", "optimizer_steps"):
            assert archived[key] == new[key], (key, archived["transitions"])
    assert result["curve"][len(old["curve"]) - 1]["transitions"] == n
    assert old["buffer_audit"] == result["buffer_audit"][: len(old["buffer_audit"])]
    with gzip.open(root / "results/m2_diagnostic_episodes.csv.gz", "rt") as fh:
        expected = [r for r in csv.DictReader(fh) if r["run_id"] == old["run_id"]]
    actual = [r for r in rows if r["transitions"] <= n]
    if snapshot["outcome"] == "ongoing":
        actual.append(snapshot)
    for archived, new in zip(expected, actual, strict=True):
        for field in archived.keys() - {"run_id"}:
            assert str(new[field]) == archived[field], (field, archived, new)
    return dict(
        source_run=old["run_id"],
        transitions=n,
        completed=old["completed_episodes"],
        partial=int(snapshot["outcome"] == "ongoing"),
        matched_rows=len(actual),
        evaluation_points=len(old["curve"]),
        buffer_windows=len(old["buffer_audit"]),
    )


def run(root, condition, algo):
    root = Path(root).resolve()
    path = root / "configs/m2_reward_sandbox.json"
    plan = json.loads(path.read_text())
    base_path, diag_path = root / plan["base_config"], root / plan["diagnostic_plan"]
    base, diag = [json.loads(p.read_text()) for p in (base_path, diag_path)]
    config_id = plan["conditions"][condition]
    settings = dict(
        base,
        config_id=config_id,
        policy_seed=plan["policy_seed"],
        scenario_stream_seed=plan["scenario_stream_seed"],
        extended_steps=plan["extended_steps"],
    )
    assert settings[algo]["gamma"] == PotentialReward.gamma
    torch.set_num_threads(settings["torch_threads"])
    parent = root / "artifacts" / config_id
    parent.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix=f"{algo}-", dir=parent))
    print(directory, flush=True)
    pitch = PitchConfig(**settings["pitch"])
    shaped = condition == "shaped"
    trace = RewardTrace(shaped=shaped)

    def probe(model, steps):
        measured = profile(
            pitch, lambda obs: bounded_prediction(model, obs), model.gamma, []
        )
        print(algo, condition, steps, measured["outcomes"]["prevention"], flush=True)
        return measured

    result, rows = train_run(
        settings,
        pitch,
        algo,
        "extended",
        directory,
        trace=trace,
        training_wrapper=PotentialReward if shaped else None,
        development_probe=probe,
    )
    result.update(
        training=summarize(trace.episodes),
        policy_seed=settings["policy_seed"],
        scenario_stream_seed=settings["scenario_stream_seed"],
        buffer_audit=trace.intervals,
        first_training_interception=next(
            (
                ep["transitions"]
                for ep in trace.episodes
                if ep["outcome"] == "interception"
            ),
            None,
        ),
    )
    stem = result["run_id"]
    ledger = directory / (stem + "-episodes.csv.gz")
    columns = [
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
        "phi_start",
        "phi_end",
    ]
    with gzip.open(ledger, "xt", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=columns, lineterminator="\n", extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)
    streams = directory / (stem + "-transition-rewards.npz")
    np.savez_compressed(
        streams,
        base=np.asarray(trace.base, dtype="float32"),
        training=np.asarray(trace.training_rewards, dtype="float32"),
    )
    assert (
        len(trace.base)
        == sum(w["checked"] for w in trace.intervals)
        == settings["extended_steps"]
    )
    manifest = dict(
        condition=condition,
        plan=plan,
        config=settings,
        artifact_directory=str(directory.relative_to(root)),
        result=result,
        episodes=ledger.name,
        episodes_sha256=digest(ledger),
        transition_rewards=streams.name,
        transition_rewards_sha256=digest(streams),
        config_sha256=digest(path),
        base_config_sha256=digest(base_path),
        diagnostic_plan_sha256=digest(diag_path),
        source_sha256={
            p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))
        },
        banks={b: [BANKS[b].start, BANKS[b].stop] for b in ("train", "development")},
        python=platform.python_version(),
        platform=platform.platform(aliased=True),
        versions={
            k: version(k) for k in ("numpy", "torch", "stable-baselines3", "gymnasium")
        },
    )
    output = directory / (stem + ".json")

    def save():
        output.write_text(
            json.dumps(manifest, separators=(",", ":"), allow_nan=False) + "\n"
        )

    save()
    if not shaped:
        manifest["sparse_prefix"] = verify_prefix(
            root, result, rows, trace.window_end[base["pilot_steps"]]
        )
        save()
    start = perf_counter()
    manifest["final_profile"] = profile_checkpoint(root, manifest, result, pitch, diag)
    manifest["final_profile_seconds"] = perf_counter() - start
    save()
    print("Verified", output, flush=True)
    return directory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=["sparse", "shaped"])
    parser.add_argument("algorithm", choices=ALGORITHMS)
    args = parser.parse_args()
    run(Path.cwd(), args.condition, args.algorithm)
