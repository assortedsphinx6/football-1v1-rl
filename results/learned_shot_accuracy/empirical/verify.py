"""Authenticate the closed ledger and recompute the registered analysis without any encounters."""

from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "src"), str(HERE.parent)]
from analysis import analyze, assignments
from football_rl.shot_accuracy import standardized_draw


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(name):
    return json.loads((HERE / name).read_bytes())


def verify():
    reg = json.loads((ROOT / "configs/learned_shot_accuracy_v1.json").read_bytes())
    receipt, entry, report = (
        read(f) for f in ("complete.json", "entry.json", "results.json")
    )
    seal_data = (HERE.parent / "seal.json").read_bytes()
    assert (
        sha(seal_data)
        == entry["seal"]
        == receipt["seal"]
        == "db37b3b5d7e6ea00f49e1114c6d1f97e71fc04a8d75267d144a20cbcf9be74f6"
    )
    assert entry["head"] == "ec03ac4487e5694f3b4a39140eff1476d6d5b13c"
    for path, digest in json.loads(seal_data)["files"].items():
        assert sha((ROOT / path).read_bytes()) == digest, path
    assert (
        entry["weights"] == receipt["immutable_weights"] and len(entry["weights"]) == 6
    )
    data = gzip.decompress((HERE / "encounters.jsonl.gz").read_bytes())
    assert (
        sha(data) == receipt["ledger_sha256"]
        and len(data) <= reg["limits"]["trace_bytes"]
    )
    assert sha((HERE / "results.json").read_bytes()) == receipt["results_sha256"]
    rows = [json.loads(line) for line in data.splitlines()]
    assert len(rows) == receipt["completed"] == reg["limits"]["encounters"]
    assert (
        sum(r["steps"] for r in rows)
        == receipt["steps"]
        <= reg["limits"]["simulator_steps"]
    )
    assert (
        receipt["learning_updates"] == 0
        and receipt["elapsed_s"] < reg["limits"]["seconds"]
    )
    plan = list(assignments(reg))
    assert len(set(plan)) == len(rows)
    prefixes = {}
    goal_line = json.loads((ROOT / "configs/m3_official.json").read_bytes())["pitch"][
        "goal_half_width"
    ]
    for row, assignment in zip(rows, plan, strict=True):
        opp, sid, keeper, deg = assignment
        assert (
            tuple(
                row[k]
                for k in ("opponent_id", "scenario_id", "keeper", "sigma_degrees")
            )
            == assignment
        )
        assert 1 <= row["steps"] <= 160 and 0 <= row["event_fraction"] <= 1
        prefix = row["prefix"]
        assert len(bytes.fromhex(prefix[1])) == 32 and 0 < prefix[0] <= row["steps"]
        assert prefixes.setdefault((opp, sid, keeper), prefix) == prefix
        release, fixed, outcome = row["release"], row["shot_fixed"], row["outcome"]
        assert row["shot"] == (release is not None) == (fixed is not None)
        assert row["base_reward"] == {"goal": -1, "truncated": 0}.get(outcome, 1)
        if release:
            assert release["z"] == (standardized_draw(sid) if deg else None)
            assert prefix[0] == release["steps"] + 1
            assert row["on_target"] == (abs(release["realized_y"]) < goal_line)
            if outcome == "save":
                assert fixed["time"] >= row["time"] - 1e-12
                detail = "on_target_save" if row["on_target"] else "off_target_contact"
            else:
                assert fixed == dict(
                    outcome=outcome,
                    time=row["time"],
                    point=[row["ball_x"], row["ball_y"]],
                )
                detail = "natural_miss" if outcome == "miss" else outcome
        else:
            assert prefix[0] == row["steps"] and row["on_target"] is None
            detail = (
                "pre_release_interception" if outcome == "interception" else outcome
            )
        assert detail == row["detail"]
    assert len(prefixes) == receipt["pre_release_pairs"] == 2304
    assert analyze(rows, reg) == report

    # Independent calculation of the primary directly from the reward field.
    scores = Counter()
    for row in rows:
        if (
            row["opponent_id"] == "adaptive"
            and "/" in row["keeper"]
            and row["base_reward"] == 1
        ):
            sign = 1 if row["keeper"].endswith("/demo") else -1
            scores[row["scenario_id"]] += sign if row["sigma_degrees"] == 4 else -sign
    starts = range(*reg["opponents"]["adaptive"])
    diff = np.array([scores[i] for i in starts])
    boot = reg["bootstrap"]
    n = len(starts)
    counts = np.random.default_rng(boot["seed"]).multinomial(
        n, np.full(n, 1 / n), size=boot["draws"]
    )
    primary = report["primary"]
    assert np.isclose(100 * diff.mean() / 3, primary["estimate_pp"])
    np.testing.assert_allclose(
        np.percentile(100 * (counts @ diff) / (3 * n), boot["percentiles"]),
        primary["ci95_pp"],
        atol=1e-12,
    )
    return dict(
        encounters=len(rows),
        cells=len(report["cells"]),
        pre_release_pairs=len(prefixes),
        registered_contrasts_reproduced=len(report["contrasts"]),
        primary=primary,
    )


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
