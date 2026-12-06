"""Sealed R3 worker. Default operation verifies resources and actors without resets."""

from dataclasses import asdict
import argparse
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time

import gymnasium
import numpy as np
import psutil
import stable_baselines3
import torch
from football_rl.config import PitchConfig
from football_rl.reactive_release import ReactiveReleaseEnv
from football_rl.r3_aim import AimEnv, targets
from .analysis import analyze_a, analyze_b, calibration, checked
from .panel import REG, PITCH, ROOT, load, sha

HERE = Path(__file__).resolve().parent
CFG = PitchConfig(**PITCH["pitch"])


def write(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def distance(p, delta):
    sq = float(delta @ delta)
    u = np.clip(-float(p @ delta) / sq, 0.0, 1.0) if sq else 0.0
    return float(np.linalg.norm(p + u * delta))


def encounter(e, sid, act, budget, spec):
    budget["resets"] += 1
    obs, info = e.reset(seed=sid, options={"scenario_id": sid})
    assert info["scenario_id"] == sid
    prefix = []
    digest = hashlib.sha256()
    swept = static = None
    for _ in range(REG["max_steps_per_encounter"]):
        before = e.state
        action = act(obs)
        if not before.shot:
            for vec in (
                before.attacker,
                before.attacker_v,
                before.keeper,
                before.keeper_v,
                before.ball,
                before.ball_v,
            ):
                digest.update(np.asarray(vec, dtype="<f8").tobytes())
            digest.update(np.float64(before.time).tobytes())
            digest.update(obs.tobytes())
            digest.update(np.asarray(action, dtype="<f8").tobytes())
            prefix.append(digest.hexdigest())
        assert budget["steps"] < spec["steps"]
        budget["steps"] += 1
        obs, _, term, trunc, info = e.step(action)
        after = e.state
        if after.shot:
            relative = before.ball - before.keeper
            delta = (after.ball - after.keeper) - relative
            gap = distance(relative, delta)
            swept = gap if swept is None else min(swept, gap)
            if not before.shot:
                ray = np.array([e.config.length, e.release.realized_y]) - before.ball
                static = distance(relative, ray)
        if term or trunc:
            return dict(
                prefix=prefix,
                scenario=asdict(e.scenario),
                static_distance=static,
                swept_distance=swept,
                **e.terminal_record(info),
            )
    raise RuntimeError("Step cap exceeded")


def census(study, stage, policies, spec, output, budget, probs=None):
    ids = range(*spec[stage])
    arms = (
        (["adaptive"] if stage == "calibration" else spec["arms"])
        if study == "a"
        else spec["timings"]
    )
    degrees = [0] if study == "a" else spec["degrees"]
    plan = list(product(ids, spec["keepers"], arms, degrees))
    assert len(set(plan)) == len(plan)
    ledger = output / (stage + ".jsonl")
    with ledger.open("xb", buffering=0) as f, torch.inference_mode():
        for sid, k, arm, d in plan:
            budget["current"] = [stage, sid, k, arm, d]
            e = (
                AimEnv(
                    CFG,
                    arm,
                    spec["uniform_tag"],
                    probs[k]["probabilities"] if probs else None,
                )
                if study == "a"
                else ReactiveReleaseEnv(
                    CFG, timing=arm, sigma_degrees=d, contact_enabled=k != "no_contact"
                )
            )
            row = dict(
                keeper=k, arm=arm, **encounter(e, sid, policies[k], budget, spec)
            )
            data = (
                json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n"
            ).encode()
            assert budget["bytes"] + len(data) <= REG["trace_bytes"]
            f.write(data)
            budget["completed"] += 1
            budget["bytes"] += len(data)
    rows = [json.loads(line) for line in ledger.read_bytes().splitlines()]
    checked(rows, plan)
    return rows


def verify(study):
    seal = json.loads((HERE / "seal.json").read_bytes())
    assert all(sha((ROOT / p).read_bytes()) == h for p, h in seal["files"].items())
    versions = [
        platform.python_version(),
        np.__version__,
        torch.__version__,
        gymnasium.__version__,
        stable_baselines3.__version__,
    ]
    assert versions == seal["versions"] and sys.flags.optimize == 0
    assert all(
        os.environ.get(k) == "1"
        for k in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "BLIS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        )
    )
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    free = shutil.disk_usage(ROOT).free
    mem = psutil.virtual_memory().available
    assert (
        free >= REG["min_free_disk_bytes"] and mem >= REG["min_available_memory_bytes"]
    )
    policies, ids = load(study, CFG)
    assert set(policies) == set(REG[study]["keepers"])
    return (
        policies,
        ids,
        dict(
            free_bytes=free,
            available_memory=mem,
            versions=versions,
            seal=sha((HERE / "seal.json").read_bytes()),
        ),
    )


def execute(study, output):
    start = time.monotonic()
    policies, identities, entry = verify(study)
    before = identities()
    output.mkdir(parents=True, exist_ok=False)
    write(output / "entry.json", dict(**entry, weights=before, pid=os.getpid()))
    budget = dict(resets=0, steps=0, completed=0, bytes=0)
    spec = REG[study]
    try:
        if study == "a":
            cal = census(study, "calibration", policies, spec, output, budget)
            fitted = calibration(cal, spec["keepers"], targets(CFG))
            write(output / "frozen_marginals.json", fitted)
            frozen = (output / "frozen_marginals.json").read_bytes()
            rows = census(
                study, "assessment", policies, spec, output, budget, json.loads(frozen)
            )
            assert frozen == (output / "frozen_marginals.json").read_bytes()
            result = analyze_a(REG, CFG, cal, rows)
            assert result["calibration"] == fitted
        else:
            rows = census(study, "assessment", policies, spec, output, budget)
            result = analyze_b(REG, rows)
        assert budget["steps"] == sum(r["steps"] for r in rows) + (
            sum(r["steps"] for r in cal) if study == "a" else 0
        )
        assert (
            budget["completed"] == budget["resets"] == spec["encounters"]
            and before == identities()
        )
        write(output / "summary.json", result)
        write(
            output / "complete.json",
            dict(
                **budget,
                elapsed=time.monotonic() - start,
                weights_after=before,
                files={p.name: sha(p.read_bytes()) for p in sorted(output.iterdir())},
            ),
        )
    except BaseException as exc:
        write(
            output / "stopped.json",
            dict(**budget, error=repr(exc), elapsed=time.monotonic() - start),
        )
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["a", "b"])
    parser.add_argument("--execute", metavar="SEAL")
    args = parser.parse_args()
    if args.execute:
        assert sha((HERE / "seal.json").read_bytes()) == args.execute
        execute(args.study, ROOT / "artifacts" / ("r3" + args.study))
    else:
        _, identities, entry = verify(args.study)
        print(json.dumps(dict(**entry, weights=identities(), resets=0)))
