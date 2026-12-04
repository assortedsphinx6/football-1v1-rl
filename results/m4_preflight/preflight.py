"""Bounded Phase B verification. No default action. See verification.md for the recorded run."""

import argparse
from collections import Counter
from contextlib import ExitStack
from functools import wraps
import gzip
import hashlib
from importlib import metadata
import json
import platform
from pathlib import Path
import subprocess
import sys
import time
import tomllib
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import pytest
import torch
from stable_baselines3 import PPO, SAC

from football_rl import (
    evaluation,
    offline_collect as collector,
    offline_learning as learning,
)
from football_rl.env import FootballEnv, Scenario
from football_rl.offline_data import (
    CONFIG,
    ROOT,
    array_hash,
    canonical,
    config,
    file_hash,
    freeze,
    load_frozen,
    require,
    schedule,
    validate,
    write_json,
)
from football_rl.opponents import BANKS
from football_rl.ppo_actions import TransformedPPO

HERE = Path(__file__).resolve().parent
LOCAL = ROOT / "artifacts/m4-phase-b"
sys.path.insert(0, str(ROOT / "tests"))
from test_offline_data import synthetic_arrays


def dependency_check():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    pins = (
        project["build-system"]["requires"]
        + project["project"]["dependencies"]
        + project["project"]["optional-dependencies"]["demo"]
    )
    versions = {}
    for pin in pins:
        name, want = pin.split("==")
        versions[name] = metadata.version(name)
        require(versions[name] == want, pin)
    require(
        sys.version_info[:2] == (3, 11)
        and Path(learning.__file__).resolve().is_relative_to(ROOT / "src"),
        "Python/package location",
    )
    output = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "pip",
            "--disable-pip-version-check",
            "--no-cache-dir",
            "check",
        ],
        text=True,
    )
    return dict(
        python=platform.python_version(),
        versions=versions,
        pip_check=output.strip(),
        platform=platform.platform(),
        imported_package=str(Path(learning.__file__).resolve().relative_to(ROOT)),
        source_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        config_sha256=file_hash(CONFIG),
    )


def regression(report_path):
    """Exercise historical unit fixtures; skip before a bank encounter, evaluation or online learn."""
    counts = Counter()
    skipped = []
    orig_reset, orig_from = FootballEnv.reset, Scenario.from_id

    @wraps(orig_reset)
    def guard_reset(env, *args, **kw):
        sid = (kw.get("options") or {}).get("scenario_id")
        if env.bank or (
            sid is not None
            and (
                any(sid in bank for bank in BANKS.values())
                or sid in range(1000, 1064)
                or sid in range(10000, 10128)
            )
        ):
            pytest.skip("Phase B excludes historical experiment-bank encounters")
        return orig_reset(env, *args, **kw)

    def guard_scenario(cls, sid, c):
        if any(sid in bank for bank in BANKS.values()):
            pytest.skip("Phase B excludes experiment-bank scenarios")
        counts["unbanked_fixture_constructions"] += 1
        return orig_from(sid, c)

    def no_learn(*args, **kwargs):
        pytest.skip("Phase B excludes online learning")

    def no_eval(*args, **kwargs):
        pytest.skip("Phase B excludes historical evaluation")

    class Report:
        def pytest_runtest_logreport(self, report):
            if report.skipped:
                skipped.append(
                    dict(test=report.nodeid, reason=str(report.longrepr[-1]))
                )
            elif report.when == "call":
                counts[report.outcome] += 1

    with ExitStack() as stack:
        for cls in (PPO, SAC, TransformedPPO):
            stack.enter_context(patch.object(cls, "learn", no_learn))
        stack.enter_context(patch.object(FootballEnv, "reset", guard_reset))
        stack.enter_context(
            patch.object(Scenario, "from_id", classmethod(guard_scenario))
        )
        for module in (evaluation,):
            stack.enter_context(patch.object(module, "evaluate", no_eval))
        code = pytest.main(["-q", "-ra", str(ROOT / "tests")], plugins=[Report()])
    write_json(
        report_path,
        dict(exit_code=int(code), counts=dict(counts), skipped=skipped),
    )
    return int(code)


def empirical():
    output = LOCAL / "empirical"
    require(
        not (HERE / "collection.json").exists(), "empirical smoke already published"
    )
    calls = Counter()
    witness = []
    reset = FootballEnv.reset
    step = FootballEnv.step
    active = None

    def watch_reset(env, *args, **kw):
        nonlocal active
        sid = kw["options"]["scenario_id"]
        plan = json.loads((output / "plan.json").read_text())
        ep = calls["reset"]
        require(
            active is None
            and ep < 8
            and sid == plan[ep][0]
            and sid in BANKS["train"]
            and env.bank == "train",
            "unauthorized encounter",
        )
        calls["reset"] += 1
        obs, info = reset(env, *args, **kw)
        active = obs.copy()
        return obs, info

    def watch_step(env, action):
        nonlocal active
        require(
            active is not None and not action.flags.writeable,
            "unexpected step/mutable command",
        )
        before, submitted = active, action.copy()
        nxt, r, t, h, info = step(env, action)
        witness.append((before, submitted, nxt.copy(), r, t, h))
        calls["step"] += 1
        active = None if t or h else nxt.copy()
        return nxt, r, t, h, info

    with (
        patch.object(FootballEnv, "reset", watch_reset),
        patch.object(FootballEnv, "step", watch_step),
    ):
        collector.collect(output, mode="empirical-smoke")
    sha = file_hash(output / "manifest.json")
    d, m = load_frozen(output, sha)
    require(calls["reset"] == 8 and active is None, "empirical budget/completeness")
    for name, values in zip(
        ("obs", "action", "next_obs", "reward", "terminated", "truncated"),
        zip(*witness),
    ):
        require(
            np.array_equal(d[name], np.asarray(values)),
            f"independent witness mismatch: {name}",
        )
    inv = json.loads((output / "inventory.json").read_text())
    expected = schedule(config(), inv["ids"], smoke=True)
    eps = validate(d, plan=expected, excluded=inv["ids"])
    smoke_ids = sorted({e["scenario_id"] for e in eps})
    exclusions = sorted(set(inv["ids"]) | set(smoke_ids))
    with collector.SNAPSHOT.open("xb") as f:
        f.write(gzip.compress(canonical(exclusions), mtime=0))
    with (HERE / "historical_sources.json.gz").open("xb") as f:
        f.write(gzip.compress(canonical(inv["sources"]), mtime=0))
    write_json(
        HERE / "collection.json",
        dict(
            kind=m["kind"],
            calls=calls,
            manifest_sha256=sha,
            files=m["files"],
            provenance=m["provenance"],
            coverage=m["coverage"],
            episodes=eps,
            smoke_ids=smoke_ids,
            official_exclusion_snapshot_sha256=file_hash(collector.SNAPSHOT),
            historical_sources=len(inv["sources"]),
            independent_step_comparisons=len(witness),
            source_inventory_sha256=file_hash(HERE / "historical_sources.json.gz"),
        ),
    )
    return 0


def synthetic():
    output = LOCAL / "synthetic"
    require(not (HERE / "synthetic.json").exists(), "synthetic fits already published")
    output.mkdir(parents=True, exist_ok=False)
    dataset = output / "fixture"
    dataset.mkdir()
    fixture = synthetic_arrays()
    before = array_hash(fixture)
    freeze(
        dataset,
        fixture,
        kind="synthetic",
        plan=None,
        excluded=(),
        provenance={
            "generator": "test_offline_data.synthetic_arrays",
            "seed": config()["preflight"]["fixture_seed"],
        },
    )
    sha = file_hash(dataset / "manifest.json")
    calls = Counter()

    def forbid(key):
        def forbidden(*args, **kwargs):
            calls[key] += 1
            raise RuntimeError(f"Optimization interaction: {key}")

        return forbidden

    runs = []
    seed = config()["preflight"]["synthetic_seed"]
    traps = []
    with ExitStack() as stack:

        def trap(obj, name):
            key = f"{obj.__name__}.{name}"
            stack.enter_context(patch.object(obj, name, forbid(key)))
            traps.append(key)

        for name in ("__init__", "reset", "step"):
            trap(FootballEnv, name)
        trap(Scenario, "from_id")
        trap(gym, "make")
        trap(gym.envs.registration, "make")
        # Cover already-imported aliases in shared orchestration and diagnostic modules.
        for name in (
            "training",
            "official",
            "behavior_diagnostics",
            "action_profiles",
            "evaluation",
        ):
            module = __import__(f"football_rl.{name}", fromlist=[name])
            for attr in (
                "rollout",
                "evaluate",
                "train_run",
                "baseline_development",
                "profile",
            ):
                if hasattr(module, attr):
                    trap(module, attr)
        for repeat in range(config()["preflight"]["repetitions"]):
            for method in ("bc", "iql"):
                tick = time.perf_counter()
                run = learning.fit(
                    dataset,
                    sha,
                    output / f"{method}-{repeat+1}",
                    method=method,
                    seed=seed,
                    kind="synthetic",
                )
                runs.append(
                    dict(
                        run,
                        repeat=repeat + 1,
                        fit_wall_seconds=time.perf_counter() - tick,
                    )
                )
    require(not calls, "optimization interaction")
    for key in (
        "initial_actor_sha256",
        "row_indices_sha256",
        "dataset_before",
        "dataset_after",
    ):
        require(len({r[key] for r in runs}) == 1, key + " pairing")
    require(
        all(r["dataset_after"] == before and r["updates"] == 100 for r in runs),
        "synthetic integrity/budget",
    )
    for method in ("bc", "iql"):
        a, b = [r for r in runs if r["method"] == method]
        for key in (
            "final_model_sha256",
            "prediction_sha256",
            "checkpoint_sha256",
            "diagnostics_sha256",
            "counters",
        ):
            require(a[key] == b[key], method + " repeat " + key)
    projection = (
        2
        * 50
        * 3
        * sum(
            max(r["optimizer_loop_seconds"] for r in runs if r["method"] == m)
            for m in ("bc", "iql")
        )
    )
    write_json(
        HERE / "synthetic.json",
        dict(
            kind="synthetic only",
            dependencies=dependency_check(),
            runs=runs,
            trap_calls={key: calls[key] for key in traps},
            projected_optimizer_seconds_with_2x_margin=projection,
        ),
    )
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", nargs="?", choices=("regression", "empirical", "synthetic")
    )
    parser.add_argument(
        "--regression-report", type=Path, default=HERE / "regression.json"
    )
    args = parser.parse_args()
    if args.mode == "regression":
        sys.exit(regression(args.regression_report))
    if args.mode:
        sys.exit(dict(empirical=empirical, synthetic=synthetic)[args.mode]())
    parser.print_help()
