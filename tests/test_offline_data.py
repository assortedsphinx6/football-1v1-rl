"""Array-only fixtures. Scenario numbers in these tests never construct an environment."""

from collections import Counter
from copy import deepcopy

import numpy as np
import pytest

from football_rl.offline_data import (
    SCHEMA,
    array_hash,
    config,
    coverage,
    file_hash,
    freeze,
    load_frozen,
    schedule,
    validate,
)


def synthetic_arrays(plan=None):
    cfg = config()
    if plan is None:
        plan = [
            (4_000_000 + i, b, i % 2, int(i >= 12)) for i in range(16) for b in range(4)
        ]
    rng = np.random.default_rng(cfg["preflight"]["fixture_seed"])
    columns = {k: [] for k in SCHEMA}
    starts = {}
    for ep, (sid, b, o, split) in enumerate(plan):
        steps = 5 + ep % 3
        states = rng.uniform(-0.95, 0.95, (steps + 1, 14)).astype("f4")
        states[:, [0, 4, 8]] = np.abs(states[:, [0, 4, 8]])
        states[:, 12] = 0
        states[:, 13] = np.arange(steps + 1) / 160
        states[0] = starts.setdefault(sid, states[0].copy())
        end = (1, 2, 3, 4)[ep % 4]
        if end != 3:
            states[2:, 12] = 1
        for i in range(steps):
            action = np.clip(rng.normal(0, 0.85, 2), -1, 1)
            outcome = end if i == steps - 1 else 0
            row = dict(
                obs=states[i],
                next_obs=states[i + 1],
                action=action,
                reward=(0, -1, 1, 1, 1)[outcome],
                terminated=bool(outcome),
                truncated=False,
                outcome=outcome,
                episode=ep,
                step=i,
                scenario_id=sid,
                behavior=b,
                opponent=o,
                split=split,
            )
            for k, v in row.items():
                columns[k].append(v)
    return {k: np.array(v, dtype=SCHEMA[k][0]) for k, v in columns.items()}


def test_full_design_and_exclusion_rejection():
    cfg = deepcopy(config())
    cfg["collection"][
        "scenario_seed"
    ] = 91  # exercise full allocation using a fixture stream
    first = schedule(cfg, ())[0][0]
    plan = schedule(cfg, {first})
    assert plan == schedule(cfg, {first})
    assert first not in [row[0] for row in plan]
    assert len(plan) == 300 and len(set(row[0] for row in plan)) == 120
    assert Counter((b, o, p) for _, b, o, p in plan) == {
        (b, o, p): (24 if p == 0 else 6) * (2 if b == 0 else 1)
        for b in range(4)
        for o in (0, 1)
        for p in (0, 1)
    }
    assert len({(sid, p) for sid, _, _, p in plan}) == 120
    cfg["collection"]["split_seed"] += 1
    changed = schedule(cfg, {first})
    assert [r[:3] for r in plan] == [r[:3] for r in changed]
    assert plan != changed
    d = synthetic_arrays(plan)
    eps = validate(d, plan=plan, excluded={first})
    assert not coverage(d, eps, cfg, official=True)["issues"]
    cfg["coverage"]["min_train_interceptions"] = 10000
    assert coverage(d, eps, cfg, official=True)["issues"] == [
        "too few training interceptions"
    ]
    assert not coverage(d, eps, cfg, official=False)["issues"]
    with pytest.raises(ValueError, match="excluded"):
        validate(d, excluded={plan[0][0]})
    with pytest.raises(ValueError, match="allocation"):
        validate(d, plan=plan[:-1])


@pytest.mark.parametrize(
    "field,index,value",
    [
        ("obs", (1, 0), float("nan")),
        ("action", (1, 1), 1.01),
        ("terminated", 0, True),
        ("step", 1, 0),
        ("behavior", 1, 3),
        ("outcome", 4, 0),
        ("reward", 0, 1),
        ("next_obs", (1, 0), 0.123),
        ("scenario_id", 0, 1),
        ("opponent", 0, 1),
        ("split", 0, 3),
        ("obs", (5, 2), 0.123),
        ("truncated", 0, True),
    ],
)
def test_malformed_row_rejected(field, index, value):
    d = synthetic_arrays()
    d[field][index] = value
    with pytest.raises(ValueError):
        validate(d)


def test_frozen_hashes_and_schema(tmp_path):
    d = synthetic_arrays()
    m = freeze(
        tmp_path,
        d,
        kind="synthetic",
        plan=None,
        excluded=(),
        provenance={"fixture": "synthetic"},
    )
    sha = file_hash(tmp_path / "manifest.json")
    a, _ = load_frozen(tmp_path, sha)
    assert array_hash(a) == array_hash(d)
    assert len(set(m["partition_hashes"].values())) == 2
    with pytest.raises(ValueError):
        a["action"][0] = 0
    with pytest.raises(FileExistsError):
        freeze(tmp_path, d, kind="synthetic", plan=None, excluded=(), provenance={})
    (tmp_path / "partition.json").write_text("[]")
    with pytest.raises(ValueError, match="partition.json"):
        load_frozen(tmp_path, sha)
    for broken in (d["action"].astype("f8"), d["action"][:, 0]):
        with pytest.raises(ValueError, match="action dtype/shape"):
            validate({**d, "action": broken})


def test_group_leakage_and_bootstrappable_timeout():
    d = synthetic_arrays()
    d["split"][d["episode"] == 1] = 1
    with pytest.raises(ValueError, match="group split"):
        validate(d)
    d["split"][d["episode"] == 1] = 0
    d["terminated"][4] = False
    d["truncated"][4] = True
    d["outcome"][4] = 5
    d["reward"][4] = 0
    with pytest.raises(ValueError, match="timeout"):
        validate(d)
    d["next_obs"][4, 13] = 1
    assert validate(d)[0]["outcome"] == "truncated"
