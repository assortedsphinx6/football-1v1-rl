"""Read-only audit. Print all split, behavior, opponent and crossed summaries as CSV."""

import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from football_rl.config import PitchConfig
from football_rl.offline_data import config, coverage, load_frozen
from football_rl.training import keeper_factories

P = Path(__file__).resolve().parent
ROOT = P.parents[1]
SHA = lambda b: hashlib.sha256(b).hexdigest()


def read(name):
    return json.loads((P / name).read_bytes())


def audit():
    for item in read("files.json"):
        data = (P / item["name"]).read_bytes()
        assert len(data) == item["bytes"] and SHA(data) == item["sha256"]
    manifest_hash = SHA((P / "manifest.json").read_bytes())
    d, m = load_frozen(P, manifest_hash)
    assert coverage(d, read("episodes.json"), config(), official=True) == m["coverage"]
    assert m["coverage"]["official_gate_applied"] and not m["coverage"]["issues"]
    prov = m["provenance"]
    assert m["kind"] == "official" and m["config_id"] == "m4-mixed-paired-v1"
    assert prov["head"] == "e679ec1d79f3d91527a050d6404062e0b5e4b212"
    for name, h in prov["source_hashes"].items():
        assert SHA((ROOT / "src/football_rl" / name).read_bytes()) == h
    snapshot = (P.parent / "m4_preflight/excluded_ids.json.gz").read_bytes()
    assert (
        SHA(snapshot)
        == "e30b3b5459326c7e612e939788783f870307c955a6c3962639fc18682bcc1553"
    )
    ids = json.loads(gzip.decompress(snapshot))
    assert ids == read("inventory.json")["ids"] and len(set(ids)) == 20366
    for name in ["plan", "inventory"]:
        assert SHA((P / (name + ".json")).read_bytes()) == prov[name + "_sha256"]
    rng = np.random.Generator(np.random.PCG64(48101))
    split = np.random.Generator(np.random.PCG64(48103))
    used = set(ids)
    plan = []
    for block in range(4):
        group = []
        while len(group) < 30:
            sid = 1000000 + 2 * int(rng.integers(450000000)) + block % 2
            if sid not in used:
                group.append(sid)
                used.add(sid)
        training = set(split.permutation(group)[:24])
        for sid in group:
            for behavior in range(4 if block < 2 else 1):
                plan.append([sid, behavior, block % 2, int(sid not in training)])
    assert plan == read("plan.json")
    names = ["greedy", "rush", "angle", "random"]
    outcomes = ["ongoing", "goal", "save", "interception", "miss", "truncated"]
    keeper = keeper_factories(
        PitchConfig(
            **json.loads((ROOT / "configs/m3_official.json").read_text())["pitch"]
        ),
        48102,
    )
    witness = read("witness.json")
    assert (
        witness["steps"] == len(d["obs"]) == m["rows"]
        and witness["resets"] == len(plan) == 300
    )
    for key, h in witness["sha256"].items():
        payload = (
            d[key].tobytes()
            if key != "outcome"
            else "".join(outcomes[i] + "\n" for i in d[key]).encode()
        )
        assert SHA(payload) == h
    ends = d["terminated"] | d["truncated"]
    assert SHA(d["next_obs"][ends].tobytes()) == prov["terminal_observation_sha256"]
    assert SHA(d["action"].tobytes()) == prov["submitted_action_sha256"]
    ledger = [
        json.loads(line) for line in (P / "completed.jsonl").read_text().splitlines()
    ]
    assert len(ledger) == len(plan)
    start = 0
    for ep, ((sid, b, o, s), entry) in enumerate(zip(plan, ledger)):
        n = entry["steps"]
        stop = start + n
        rows = slice(start, stop)
        for key, v in zip(
            ["episode", "scenario_id", "behavior", "opponent", "split"],
            [ep, sid, b, o, s],
        ):
            assert np.all(d[key][rows] == v)
        assert np.array_equal(d["step"][rows], np.arange(n))
        assert np.array_equal(
            d["obs"][start + 1 : stop], d["next_obs"][start : stop - 1]
        )
        assert entry == dict(
            episode=ep,
            scenario_id=sid,
            behavior=names[b],
            steps=n,
            outcome=outcomes[d["outcome"][stop - 1]],
        )
        policy = keeper[names[b]](sid)
        np.testing.assert_array_equal(
            d["action"][rows], [policy(obs) for obs in d["obs"][rows]]
        )
        start = stop
    assert start == len(ends)
    writer = None
    for s, splitname in enumerate(["train", "validation"]):
        part = d["split"] == s
        for b in [None, *range(4)]:
            for o in [None, 0, 1]:
                mask = part.copy()
                if b is not None:
                    mask &= d["behavior"] == b
                if o is not None:
                    mask &= d["opponent"] == o
                n = int(mask.sum())
                goals, saves, ints, misses, timeouts = np.bincount(
                    d["outcome"][mask], minlength=6
                )[1:].tolist()
                episodes = int(ends[mask].sum())
                flight = int(d["obs"][mask, 12].sum())
                if s == 0 and b is None and o is not None:
                    assert goals >= 10 and saves + ints + misses >= 10 and flight >= 50
                if s == 0 and b is None and o is None:
                    assert ints >= 10
                assert timeouts == 0
                row = dict(
                    split=splitname,
                    behavior="all" if b is None else names[b],
                    opponent="all" if o is None else ["direct", "dribbling"][o],
                    episodes=episodes,
                    scenarios=len(set(d["scenario_id"][mask])),
                    rows=n,
                    goals=goals,
                    saves=saves,
                    interceptions=ints,
                    misses=misses,
                    truncations=timeouts,
                    prevention=(saves + ints + misses) / (episodes - timeouts),
                    mean_resolved_return=(episodes - timeouts - 2 * goals)
                    / (episodes - timeouts),
                    mean_length=n / episodes,
                    episode_share=episodes / int(ends[part].sum()),
                    row_share=n / int(part.sum()),
                    pre_shot=n - flight,
                    flight=flight,
                )
                a = d["action"][mask]
                state = d["obs"][mask]
                for axis, label in enumerate(["x", "y"]):
                    for q, v in zip(
                        ["min", "q25", "median", "q75", "max"],
                        np.quantile(a[:, axis], [0, 0.25, 0.5, 0.75, 1]),
                    ):
                        row["action_" + label + "_" + q] = v
                    row[label + "_lower_mass"] = np.mean(a[:, axis] == -1)
                    row[label + "_upper_mass"] = np.mean(a[:, axis] == 1)
                for label, values in [
                    ("keeper_depth_m", (1 - state[:, 4]) * 25),
                    ("keeper_y_m", state[:, 5] * 12),
                ]:
                    row[label + "_min"] = values.min()
                    row[label + "_max"] = values.max()
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)


if __name__ == "__main__":
    audit()
