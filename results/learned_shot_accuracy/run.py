"""One released census of the fixed learned-policy panel. Defaults to read-only verification."""

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import shutil
import signal
import struct
import subprocess
import sys
import time
import zipfile
from importlib.metadata import version
from pathlib import Path

PROCESS_START = time.monotonic()
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(HERE)]

import numpy as np
import torch
from stable_baselines3.common.torch_layers import FlattenExtractor
from stable_baselines3.sac.policies import Actor
from football_rl.config import PitchConfig
from football_rl.evaluation import positioning_keeper, stationary
from football_rl.shot_accuracy_env import ShotAccuracyEnv
from analysis import analyze, assignments

CONFIG = ROOT / "configs/learned_shot_accuracy_v1.json"
REG = json.loads(CONFIG.read_bytes())
PITCH = json.loads((ROOT / "configs/m3_official.json").read_bytes())
OUTPUT = ROOT / "artifacts/learned-shot-accuracy-v1"
THREAD_VARS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
)


def require(test, message):
    if not test:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def source_file(name):
    path = "results/m3_failure_modes/demo_init_scientific/" + name
    return subprocess.check_output(
        ["git", "show", REG["actor_checkpoint"] + ":" + path], cwd=ROOT
    )


def load_panel():
    archive = source_file("native_evidence.zip")
    require(sha(archive) == REG["archive_sha256"], "Published archive digest")
    snapshots = {
        (int(r["seed"]), r["arm"]): r["actor_file_sha256"]
        for r in csv.DictReader(source_file("snapshots.csv").decode().splitlines())
        if r["step"] == "102400"
    }
    expected = {(a["seed"], a["arm"]): a["sha256"] for a in REG["actors"]}
    require(expected == snapshots and len(expected) == 6, "Terminal snapshot census")
    env = ShotAccuracyEnv(PitchConfig(**PITCH["pitch"]))  # spaces only
    actors = {}
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        for (seed, arm), digest in expected.items():
            label = f"{seed}/{arm}"
            member = label + "/actor-102400.pt"
            require(z.namelist().count(member) == 1, "Ambiguous snapshot")
            data = z.read(member)
            witness = json.loads(z.read(label + "/checkpoint-102400.json"))
            require(
                sha(data) == digest == witness["actor_file_sha256"], "Checkpoint digest"
            )
            encoder = FlattenExtractor(env.observation_space)
            actor = Actor(
                env.observation_space,
                env.action_space,
                PITCH["sac"]["policy_kwargs"]["net_arch"],
                encoder,
                encoder.features_dim,
            )
            actor.load_state_dict(
                torch.load(io.BytesIO(data), map_location="cpu", weights_only=True),
                strict=True,
            )
            actors[label] = actor.requires_grad_(False).eval()
    return actors


def weights(actors):
    return {
        k: sha(
            b"".join(t.detach().numpy().tobytes() for t in actor.state_dict().values())
        )
        for k, actor in actors.items()
    }


def record_state(digest, s):
    digest.update(struct.pack("<qd?", s.steps, s.time, s.shot))
    for v in (s.attacker, s.attacker_v, s.keeper, s.keeper_v, s.ball, s.ball_v):
        digest.update(np.asarray(v, dtype="<f8").tobytes())


def encounter(env, obs, policy, keeper, budget, limits):
    prefix = hashlib.sha256()
    frames = 0
    for _ in range(limits["steps_per_encounter"]):
        require(budget["steps"] < limits["simulator_steps"], "Simulator step ceiling")
        action = policy(obs)
        if not env.state.shot:
            frames += 1
            record_state(prefix, env.state)
            prefix.update(obs.tobytes())
            prefix.update(np.asarray(action, dtype="<f8").tobytes())
        obs, _, terminal, trunc, info = env.step(action)
        budget["steps"] += 1
        if terminal or trunc:
            if not env.state.shot:
                record_state(prefix, env.state)
            return dict(
                keeper=keeper,
                prefix=[frames, prefix.hexdigest()],
                **env.terminal_record(info),
            )
    raise RuntimeError("Registered horizon exceeded")


def verify():
    seal_data = (HERE / "seal.json").read_bytes()
    seal = json.loads(seal_data)
    for path, digest in seal["files"].items():
        require(sha((ROOT / path).read_bytes()) == digest, "Source seal: " + path)
    actual = dict(
        python=platform.python_version(),
        architecture=platform.machine(),
        system=platform.system(),
        **{k: version(k) for k in seal["packages"]},
    )
    require(actual == seal["runtime"], "Pinned runtime")
    require(all(os.environ.get(k) == "1" for k in THREAD_VARS), "Thread settings")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    return sha(seal_data), load_panel()


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def execute(actors, seal, started):
    limits = REG["limits"]
    plan = list(assignments(REG))
    require(len(plan) == len(set(plan)) == limits["encounters"], "Plan census")
    require(shutil.disk_usage(ROOT).free >= limits["min_free_bytes"], "Free storage")
    pitch = PitchConfig(**PITCH["pitch"])
    policies = {
        k: (lambda obs, actor=a: actor.predict(obs, deterministic=True)[0])
        for k, a in actors.items()
    }
    policies.update({k: positioning_keeper(pitch, k) for k in ("rush", "angle")})
    policies["no_contact"] = stationary
    before = weights(actors)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    budget = dict(steps=0, completed=0)
    try:
        write(
            OUTPUT / "entry.json",
            dict(
                seal=seal,
                pid=os.getpid(),
                head=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                ).strip(),
                weights=before,
            ),
        )
        ledger = OUTPUT / "encounters.jsonl"
        with ledger.open("xb", buffering=0) as trace, torch.inference_mode():
            for opp, sid, keeper, degree in plan:
                env = ShotAccuracyEnv(
                    pitch,
                    opponent=opp,
                    contact_enabled=keeper != "no_contact",
                    sigma_degrees=degree,
                )
                obs, info = env.reset(seed=sid, options={"scenario_id": sid})
                require(
                    (info["opponent_id"], info["scenario_id"]) == (opp, sid),
                    "Reset binding",
                )
                row = encounter(env, obs, policies[keeper], keeper, budget, limits)
                line = (json.dumps(row, allow_nan=False) + "\n").encode()
                require(
                    trace.tell() + len(line) <= limits["trace_bytes"], "Trace ceiling"
                )
                trace.write(line)
                budget["completed"] += 1
                if degree == 0:
                    paired_prefix = row["prefix"]
                else:
                    require(
                        row["prefix"] == paired_prefix, "Pre-release behavior changed"
                    )
        rows = [json.loads(line) for line in ledger.read_bytes().splitlines()]
        require(
            sum(r["steps"] for r in rows) == budget["steps"]
            and len(rows) == limits["encounters"],
            "Ledger accounting",
        )
        require(weights(actors) == before, "Actor mutation")
        result = analyze(rows, REG)
        write(OUTPUT / "results.json", result)
        elapsed = time.monotonic() - started
        require(elapsed < limits["seconds"], "Deadline")
        write(
            OUTPUT / "complete.pending",
            dict(
                **budget,
                learning_updates=0,
                seal=seal,
                ledger_sha256=sha(ledger.read_bytes()),
                results_sha256=sha((OUTPUT / "results.json").read_bytes()),
                immutable_weights=before,
                elapsed_s=elapsed,
                pre_release_pairs=len(rows) // 2,
            ),
        )
        (OUTPUT / "complete.pending").rename(OUTPUT / "complete.json")
    except BaseException as e:
        write(
            OUTPUT / "stopped.json",
            dict(**budget, error=repr(e), elapsed_s=time.monotonic() - started),
        )
        raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--execute-approved", metavar="SEAL")
    args = cli.parse_args()
    started = PROCESS_START
    if args.execute_approved:

        def deadline(*_):
            raise TimeoutError("Registered execution deadline")

        signal.signal(signal.SIGALRM, deadline)
        remaining = REG["limits"]["seconds"] - 5 - (time.monotonic() - started)
        require(remaining > 0, "Startup exceeded deadline")
        signal.setitimer(signal.ITIMER_REAL, remaining)
    seal, actors = verify()
    if args.execute_approved:
        require(seal == args.execute_approved, "Owner-released seal")
        execute(actors, seal, started)
    else:
        print(
            json.dumps(
                dict(seal=seal, authenticated=list(actors), encounters=0, updates=0)
            )
        )
