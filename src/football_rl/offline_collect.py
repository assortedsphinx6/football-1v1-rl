"""Explicit M4 train-bank collection. No collection on import or default invocation."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import platform
import subprocess
from importlib.metadata import version
from zipfile import ZipFile

import numpy as np

from .config import PitchConfig
from .env import FootballEnv
from .offline_data import (
    BEHAVIORS,
    CONFIG,
    OUTCOMES,
    ROOT,
    SCHEMA,
    canonical,
    config,
    file_hash,
    freeze,
    require,
    schedule,
    write_json,
)
from .opponents import BANKS, TRAIN_OPPONENTS
from .training import keeper_factories

SNAPSHOT = ROOT / "results/m4_preflight/excluded_ids.json.gz"


def id_fields(obj, in_ids=False):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield from id_fields(
                value, key == "scenario_id" or key.endswith("scenario_ids")
            )
    elif isinstance(obj, list):
        for value in obj:
            yield from id_fields(value, in_ids)
    elif in_ids and isinstance(obj, int):
        yield obj


def inventory(root):
    """Inspect historical ID-bearing records. A checkpoint or a bank range is not an ID list."""
    ids, sources = set(), {}

    def inspect(name, payload):
        if name.endswith(".gz"):
            data = gzip.decompress(payload)
        else:
            data = payload
        if ".csv" in name:
            rows = csv.DictReader(io.StringIO(data.decode()))
            values = (int(r["scenario_id"]) for r in rows if r.get("scenario_id"))
        else:
            values = id_fields(json.loads(data))
        available = {sid for sid in values if sid in BANKS["train"]}
        ids.update(available)
        sources[name] = dict(
            sha256=hashlib.sha256(payload).hexdigest(), eligible_ids=len(available)
        )

    for checkout in (root, root.parent / "football-1v1-rl-m3"):
        for dirname in ("results", "artifacts"):
            directory = checkout / dirname
            for p in sorted(directory.rglob("*")):
                rel = str(p.relative_to(directory))
                if (
                    "final" in rel.lower()
                    or rel.startswith(
                        ("m4", "mpl/", "ipython/", "jupyter/", "notebook-review")
                    )
                    or "notebook" in p.name
                    or "cells" in p.name
                ):
                    continue
                if (
                    p.name.endswith((".csv", ".csv.gz", ".json", ".json.gz"))
                    and p.is_file()
                ):
                    inspect(str(p.relative_to(root.parent)), p.read_bytes())
    # M2 unit fixtures explicitly enumerate these scenarios outside saved experiment ledgers.
    for filename, count in (("test_shaping.py", 12), ("test_action_sandbox.py", 18)):
        p = root / "tests" / filename
        ids.update(BANKS["train"][:count])
        sources[str(p.relative_to(root))] = dict(
            sha256=file_hash(p),
            eligible_ids=count,
            rule="train.start + i for i in range(count)",
        )
    archive = root.parent / "independent-ppo-diagnostics-18b8708.zip"
    if archive.is_file():
        with ZipFile(archive) as z:
            for name in (
                "SUPERVISED_CAPACITY_DIAGNOSTIC_ONLY/dataset_manifest.json",
                "frozen_gae/protocol.json",
            ):
                inspect(f"{archive.name}/{name}", z.read(name))
    archive2 = root / "results/m2_action_sandbox.zip"
    with ZipFile(archive2) as z:
        for name in sorted(z.namelist()):
            if name.startswith("m2_action_sandbox/") and name.endswith(
                (".json", ".csv.gz", ".json.gz")
            ):
                inspect(f"results/{archive2.name}/{name}", z.read(name))
    if SNAPSHOT.is_file():
        receipt = json.loads((SNAPSHOT.parent / "collection.json").read_text())
        require(
            file_hash(SNAPSHOT) == receipt["official_exclusion_snapshot_sha256"],
            "exclusion snapshot hash",
        )
        snapshot = json.loads(gzip.decompress(SNAPSHOT.read_bytes()))
        require(
            set(receipt["smoke_ids"]).issubset(snapshot),
            "smoke IDs missing from snapshot",
        )
        ids.update(snapshot)
        sources["results/m4_preflight/excluded_ids.json.gz"] = dict(
            sha256=file_hash(SNAPSHOT)
        )
    elif not archive.is_file():
        raise ValueError("historical independent diagnostic ID inventory unavailable")
    return ids, sources


def collect(output, *, mode):
    require(
        mode in ("empirical-smoke", "official"), "explicit collection mode required"
    )
    cfg = config()
    smoke = mode == "empirical-smoke"
    if smoke and SNAPSHOT.exists():
        raise ValueError("Phase B empirical collection already recorded")
    if not smoke:
        require(
            SNAPSHOT.is_file(),
            "historical and Phase B smoke exclusion snapshot required",
        )
    output.mkdir(parents=True, exist_ok=False)
    excluded, sources = inventory(ROOT)
    plan = schedule(cfg, excluded, smoke=smoke)
    require(
        len(plan) == (8 if smoke else cfg["collection"]["episodes"]),
        "collection budget",
    )
    write_json(output / "inventory.json", dict(ids=sorted(excluded), sources=sources))
    write_json(output / "plan.json", plan)
    pitch = PitchConfig(
        **json.loads((ROOT / cfg["environment"]["config"]).read_text())["pitch"]
    )
    policies = keeper_factories(pitch, cfg["collection"]["random_keeper_seed"])
    env = FootballEnv(config=pitch, bank="train")
    columns = {k: [] for k in SCHEMA}
    submitted = hashlib.sha256()
    terminal_obs = hashlib.sha256()
    # Keep completed episode records available even if a later encounter fails.
    with (output / "completed.jsonl").open("x") as ledger:
        try:
            for ep, (sid, b, o, split) in enumerate(plan):
                require(sid in BANKS["train"] and sid not in excluded, "ineligible ID")
                policy = policies[BEHAVIORS[b]](sid)
                obs, info = env.reset(options={"scenario_id": sid})
                step = 0
                while True:
                    require(
                        info["bank"] == "train"
                        and info["scenario_id"] == sid
                        and info["opponent_id"] == TRAIN_OPPONENTS[o]
                        and info["steps"] == step,
                        "environment identity/step",
                    )
                    state = obs.copy()
                    action = np.array(policy(obs), dtype=np.float32, copy=True)
                    require(
                        env.action_space.contains(action), "unbounded submitted action"
                    )
                    action.flags.writeable = False
                    submitted.update(action.tobytes())
                    obs, reward, terminated, truncated, info = env.step(action)
                    record = dict(
                        obs=state,
                        action=action,
                        next_obs=obs.copy(),
                        reward=reward,
                        terminated=terminated,
                        truncated=truncated,
                        episode=ep,
                        step=step,
                        scenario_id=sid,
                        behavior=b,
                        opponent=o,
                        split=split,
                        outcome=OUTCOMES.index(info["outcome"]),
                    )
                    require(
                        info["base_reward"] == reward
                        and info["steps"] == step + 1
                        and info["scenario_id"] == sid
                        and info["opponent_id"] == TRAIN_OPPONENTS[o]
                        and info["bank"] == "train",
                        "returned transition metadata",
                    )
                    for k, v in record.items():
                        columns[k].append(v)
                    step += 1
                    if terminated or truncated:
                        terminal_obs.update(obs.tobytes())
                        print(
                            json.dumps(
                                dict(
                                    episode=ep,
                                    scenario_id=sid,
                                    behavior=BEHAVIORS[b],
                                    steps=step,
                                    outcome=info["outcome"],
                                )
                            ),
                            file=ledger,
                            flush=True,
                        )
                        break
        finally:
            env.close()
    d = {k: np.asarray(v, dtype=SCHEMA[k][0]) for k, v in columns.items()}
    require(
        hashlib.sha256(d["action"].tobytes()).digest() == submitted.digest(),
        "submitted action export",
    )
    ends = d["terminated"] | d["truncated"]
    require(
        hashlib.sha256(d["next_obs"][ends].tobytes()).digest() == terminal_obs.digest(),
        "final observation export",
    )
    metadata = dict(
        bank="train",
        head=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        source_hashes={
            p.name: file_hash(p)
            for p in sorted((ROOT / "src/football_rl").glob("*.py"))
        },
        python=platform.python_version(),
        versions={
            k: version(k) for k in ("numpy", "gymnasium", "torch", "stable-baselines3")
        },
        inventory_sha256=file_hash(output / "inventory.json"),
        plan_sha256=file_hash(output / "plan.json"),
        ids_sha256=hashlib.sha256(canonical(sorted(excluded))).hexdigest(),
        excluded_count=len(excluded),
        config_sha256=file_hash(CONFIG),
        random_keeper_seed=cfg["collection"]["random_keeper_seed"],
        submitted_action_sha256=submitted.hexdigest(),
        terminal_observation_sha256=terminal_obs.hexdigest(),
    )
    m = freeze(output, d, kind=mode, plan=plan, excluded=excluded, provenance=metadata)
    require(
        not m["coverage"]["issues"], "coverage requires review; collection preserved"
    )
    return m


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("empirical-smoke", "official"), nargs="?")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--authorize-official-collection", action="store_true")
    args = parser.parse_args(argv)
    if not args.mode:
        parser.print_help()
        return
    if not args.output or (
        args.mode == "official" and not args.authorize_official_collection
    ):
        parser.error(
            "provide a fresh output directory and explicit authorization for an official collection"
        )
    collect(args.output, mode=args.mode)


if __name__ == "__main__":
    main()
