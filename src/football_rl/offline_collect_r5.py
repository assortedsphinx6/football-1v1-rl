"""Portable R5 v1. Inventory is read-only; collection requires the sealed R5a list."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from .config import PitchConfig
from .env import FootballEnv
from .offline_data import (ROOT, BEHAVIORS, OUTCOMES, SCHEMA, array_hash, canonical,
                           config, coverage, file_hash, require, write_json)
from .opponents import TRAIN_OPPONENTS
from .qa.m4_inventory import audit

BASE = 1990100000
IID = range(1990200000, 1990200200)
ADAPTIVE = range(1990201000, 1990201100)
RESULT = ROOT / "results/r5a"
RAW = ROOT / "artifacts/r5a-v1"
ALLOW = ROOT / "configs/r5a_assignments.json"
RANDOM = 1990300300


def inventory():
    audit()
    path = ROOT / "results/m4_dataset/inventory.json"
    record = json.loads(path.read_bytes())
    return dict(inventory=file_hash(path), exclusions=len(record["ids"]),
                plan=file_hash(path.with_name("plan.json")), members=25, episodes=300)


def assignments():
    """Shuffle within each equal group/opponent stratum, then split and nest."""
    rng = np.random.default_rng(1990300400)
    rows = []
    for group in (0, 1):
        for parity in (0, 1):
            ids = np.arange(BASE + 300 * group + parity, BASE + 300 * (group + 1), 2)
            for i, sid in enumerate(rng.permutation(ids)):
                split = int(i >= 120)
                nested = i < 24 or 120 <= i < 126
                for behavior in range(1 if group else 4):
                    rows.append([int(sid), behavior, parity, split, nested])
    return rows


def allow_list(path=ALLOW):
    rows = json.loads(path.read_bytes())
    require(canonical(rows) == canonical(assignments()), "R5a allow-list mismatch")
    return rows


def pitch():
    return PitchConfig(**json.loads((ROOT / config()["environment"]["config"]).read_bytes())["pitch"])


def episode(env, sid, opponent, policy):
    obs, info = env.reset(options={"scenario_id": sid})
    for step in range(160):
        require(info["scenario_id"] == sid and info["opponent_id"] == opponent
                and info["steps"] == step, "reset/step identity")
        state = obs.copy()
        action = np.array(policy(state.copy()), dtype=np.float32, copy=True)
        require(env.action_space.contains(action), "submitted action bounds")
        action.flags.writeable = False
        obs, reward, terminated, truncated, info = env.step(action)
        require(info["scenario_id"] == sid and info["opponent_id"] == opponent
                and info["steps"] == step + 1 and info["base_reward"] == reward,
                "transition identity")
        yield dict(obs=state, action=action, next_obs=obs.copy(), reward=reward,
                   terminated=terminated, truncated=truncated, step=step,
                   outcome=OUTCOMES.index(info["outcome"]))
        if terminated or truncated:
            return
    raise ValueError("episode exceeded registered horizon")


def collect(path, directory):
    from .training import keeper_factories
    inventory()
    plan = allow_list(path)
    directory.mkdir(exist_ok=False, parents=True)
    pitch_config = pitch()
    policies = keeper_factories(pitch_config, RANDOM)
    envs = [FootballEnv(config=pitch_config, opponent=o) for o in TRAIN_OPPONENTS]
    columns = {k: [] for k in SCHEMA}
    actions, endings = hashlib.sha256(), hashlib.sha256()
    with (directory / "encounters.jsonl").open("x", buffering=1) as ledger:
        for ep, (sid, b, o, split, nested) in enumerate(plan):
            print(json.dumps([ep, sid, b, "begin"]), file=ledger)
            policy = policies[BEHAVIORS[b]](sid)
            for row in episode(envs[o], sid, TRAIN_OPPONENTS[o], policy):
                actions.update(row["action"].tobytes())
                row.update(episode=ep, scenario_id=sid, opponent=o, behavior=b, split=split)
                for k, value in row.items():
                    columns[k].append(value)
            endings.update(row["next_obs"].tobytes())
            print(json.dumps([ep, sid, b, "end", row["step"]+1, row["outcome"]]), file=ledger)
    for env in envs:
        env.close()
    data = {k: np.asarray(columns[k], dtype=SCHEMA[k][0]) for k in SCHEMA}
    require(hashlib.sha256(data["action"].tobytes()).digest() == actions.digest()
            and hashlib.sha256(data["next_obs"][data["outcome"] != 0].tobytes()).digest()
            == endings.digest(), "submitted action/final observation export")
    return data


def check(data, plan):
    require(set(data) == set(SCHEMA), "columns")
    n = len(data["obs"])
    for key, (dtype, shape) in SCHEMA.items():
        v = data[key]
        require(v.shape == (n, *shape) and v.dtype == dtype and np.isfinite(v).all(), key)
    for key in ("obs", "next_obs"):
        obs = data[key]
        lower = [0,-1,-1,-1]*3 + [0,0]
        require(((obs >= lower) & (obs <= 1)).all() and np.isin(obs[:,12], [0,1]).all(), key)
    require((np.abs(data["action"]) <= 1).all(), "actions")
    outcome = data["outcome"]
    require((outcome < len(OUTCOMES)).all() and np.array_equal(
        data["reward"], np.array([0,-1,1,1,1,0])[outcome]), "rewards")
    require(np.array_equal(data["terminated"], (outcome > 0) & (outcome < 5))
            and np.array_equal(data["truncated"], outcome == 5), "end flags")
    require((data["next_obs"][outcome == 5,13] == 1).all()
            and (data["next_obs"][outcome == 3,12] == 0).all(), "terminal observation")
    last = outcome != 0
    require(last[-1] and np.array_equal(data["next_obs"][:-1][~last[:-1]],
            data["obs"][1:][~last[:-1]]), "transition continuity")
    bounds = np.r_[0, np.flatnonzero(last)+1]
    require(len(bounds) == len(plan)+1, "episode count")
    episodes, initial = [], {}
    for ep, (i,j) in enumerate(zip(bounds[:-1], bounds[1:])):
        sid,b,o,s,_ = plan[ep]
        require(0 < j-i <= 160 and np.array_equal(data["step"][i:j], np.arange(j-i)), "steps")
        for k,v in zip(("episode","scenario_id","behavior","opponent","split"), (ep,sid,b,o,s)):
            require((data[k][i:j] == v).all(), "allocation " + k)
        require(np.array_equal(initial.setdefault(sid,data["obs"][i]),data["obs"][i]), "paired start")
        episodes.append(dict(behavior=BEHAVIORS[b], scenario_id=sid, split=s,
                        opponent=TRAIN_OPPONENTS[o], rows=int(j-i), outcome=OUTCOMES[outcome[j-1]]))
    return episodes


def subset(data, plan):
    keep = np.array([row[4] for row in plan])
    selected = {k:v[keep[data["episode"]]] for k,v in data.items()}
    selected["episode"] = (keep.cumsum()-1)[selected["episode"]].astype("int32")
    return selected


def freeze(data, directory, plan):
    episodes = check(data, plan)
    directory.mkdir()
    with (directory / "transitions.npz").open("xb") as f:
        np.savez_compressed(f, **data)
    manifest = dict(allow_list=file_hash(ALLOW), episodes=len(plan), rows=len(data["obs"]),
                    npz=file_hash(directory/"transitions.npz"), content=array_hash(data),
                    partitions=[array_hash(data, data["split"] == s) for s in (0,1)],
                    coverage=coverage(data, episodes, config(), official=False))
    write_json(directory/"manifest.json", manifest)
    return file_hash(directory/"manifest.json")


def read(directory, digest, plan):
    require(file_hash(directory/"manifest.json") == digest, "manifest digest")
    m = json.loads((directory/"manifest.json").read_bytes())
    require(m["allow_list"] == file_hash(ALLOW) and file_hash(directory/"transitions.npz") == m["npz"], "data files")
    with np.load(directory/"transitions.npz", allow_pickle=False) as z:
        d = dict(z)
    check(d, plan)
    require(array_hash(d) == m["content"] and
            [array_hash(d,d["split"]==s) for s in (0,1)] == m["partitions"], "array digest")
    for a in d.values():
        a.flags.writeable = False
    return d


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["inventory"])
    parser.parse_args()
    print(json.dumps(inventory(), sort_keys=True))
