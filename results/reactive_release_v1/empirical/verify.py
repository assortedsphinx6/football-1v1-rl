"""Authenticate the saved factorial result without importing the simulator."""

from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DETAILS = (
    "pre_release_interception",
    "on_target_save",
    "off_target_contact",
    "natural_miss",
    "goal",
    "truncated",
)


def verify():
    receipt = json.loads((HERE / "receipt.json").read_text())
    for path, digest in (
        receipt["sha256"] | receipt["preflight"]["source_sha256"]
    ).items():
        assert sha256((ROOT / path).read_bytes()).hexdigest() == digest, path
    raw = gzip.decompress((HERE / "encounters.jsonl.gz").read_bytes())
    assert sha256(raw).hexdigest() == receipt["uncompressed_ledger_sha256"]
    rows = [json.loads(line) for line in raw.splitlines()]
    reg = json.loads((ROOT / "configs/reactive_release_v1.json").read_text())
    report = json.loads((HERE / "summary.json").read_text())
    ids = range(*reg["adaptive_ids_half_open"])
    plan = list(product(ids, reg["timing"], reg["sigma_degrees"], reg["keeper"]))
    assert len(rows) == len(plan) == report["encounters"] == 3072
    assert (
        sum(r["steps"] for r in rows) == report["steps"] <= reg["limits"]["total_steps"]
    )
    assert (
        len(raw) <= reg["limits"]["trace_bytes"]
        and report["seconds"] <= reg["limits"]["seconds"]
    )
    by_cell, outcomes, draws, prefixes = defaultdict(list), {}, {}, {}
    for r, (sid, t, d, k) in zip(rows, plan):
        assert (r["scenario_id"], r["timing"], r["sigma_degrees"], r["keeper"]) == (
            sid,
            t,
            d,
            k,
        )
        assert r["opponent_id"] == "adaptive" and 1 <= r["steps"] <= 160
        rel, cf = r["release"], r["shot_fixed"]
        assert r["shot"] == (rel is not None) == (cf is not None)
        detail = r["outcome"]
        if rel:
            assert r["on_target"] == (abs(rel["realized_y"]) < 3.66)
            assert r["release_depth"] == 25 - rel["origin"][0]
            if d:
                assert (
                    -3 <= rel["z"] <= 3 and draws.setdefault(sid, rel["z"]) == rel["z"]
                )
            else:
                assert rel["z"] is None and rel["intended_y"] == rel["realized_y"]
            if r["release_reason"] == "pressure":
                assert t == "reactive" and r["release_depth"] <= 14
                p = np.subtract(rel["origin"], rel["keeper"])
                v = np.subtract(r["incoming_ball_v"], rel["keeper_v"])
                tau = r["trigger_ttc"]
                assert p @ v < 0 and 0 < tau <= 0.5
                assert np.isclose(np.linalg.norm(p + tau * v), 0.7, rtol=0, atol=1e-9)
            else:
                assert r["release_reason"] == "mandatory" and r["trigger_ttc"] is None
            if detail == "save":
                assert k != "no_contact" and cf["time"] >= r["time"] - 1e-12
                detail = "on_target_save" if r["on_target"] else "off_target_contact"
                assert cf["outcome"] == ("goal" if r["on_target"] else "miss")
            else:
                assert cf == dict(
                    outcome=detail, time=r["time"], point=[r["ball_x"], r["ball_y"]]
                )
                if detail == "miss":
                    detail = "natural_miss"
            prefix = [
                rel[f]
                for f in ("time", "steps", "origin", "keeper", "keeper_v", "intended_y")
            ]
        else:
            assert (
                detail == "interception"
                and r["release_reason"] is r["trigger_ttc"] is None
            )
            detail = "pre_release_interception"
            prefix = [r[f] for f in ("time", "steps", "ball_x", "ball_y")]
        prefix += [r["trigger_ttc"], r["incoming_ball_v"]]
        assert prefixes.setdefault((sid, t, k), prefix) == prefix
        assert r["detail"] == detail and r["base_reward"] == {
            "goal": -1,
            "truncated": 0,
        }.get(detail, 1)
        outcomes[sid, t, d, k] = int(r["base_reward"] == 1)
        by_cell[t, d, k].append(r)

    assert len(by_cell) == len(report["cells"]) == 12
    for c in report["cells"]:
        group = by_cell[c["timing"], c["sigma_degrees"], c["keeper"]]
        counts = Counter(r["detail"] for r in group)
        assert all(counts[k] == c[k] for k in DETAILS)
        i, s, o, m, g, trunc = (counts[k] for k in DETAILS)
        n = len(group)
        released = [r for r in group if r["shot"]]
        pressed = [r for r in released if r["release_reason"] == "pressure"]
        assert n == c["assigned"] == 256 and trunc == 0
        assert c["pressure"] == len(pressed) and c["mandatory"] == len(released) - len(
            pressed
        )
        assert (
            c["active_defense_per_assigned"] == (i + s) / n
            and c["prevention_all_assigned"] == (i + s + o + m) / n
        )
        assert c["shot_fixed_goals_saved"] == s and c["on_target_releases"] == s + g
        for subset, published in [
            (released, c["release_means"]),
            (pressed, c["pressure_release_means"]),
        ]:
            if not subset:
                assert published is None
                continue
            for field, source, nested in (
                ("depth_m", "release_depth", False),
                ("time_s", "time", True),
                ("ball_xy", "origin", True),
                ("keeper_xy", "keeper", True),
                ("keeper_vxy", "keeper_v", True),
                ("ball_vxy", "incoming_ball_v", False),
            ):
                vals = [(r["release"] if nested else r)[source] for r in subset]
                np.testing.assert_allclose(
                    np.mean(vals, axis=0), published[field], rtol=1e-12
                )
    gap = {}
    for t, d in product(reg["timing"], reg["sigma_degrees"]):
        gap[t, d] = np.array(
            [outcomes[j, t, d, "rush"] - outcomes[j, t, d, "angle"] for j in ids]
        )
        assert 100 * gap[t, d].mean() == report["gap_pp"][t][str(d)]
    effects = (gap["reactive", 4] - gap["reactive", 0]) - (
        gap["fixed", 4] - gap["fixed", 0]
    )
    assert 100 * effects.mean() == report["interaction_pp"]
    assert dict(Counter(map(str, effects))) == report["id_effect_counts"]
    rng = np.random.Generator(np.random.PCG64(reg["bootstrap_seed"]))
    bootstrap = []
    for start in range(0, reg["bootstrap_draws"], 200):
        indices = rng.integers(
            len(ids), size=(min(200, reg["bootstrap_draws"] - start), len(ids))
        )
        bootstrap.extend(100 * effects[indices].mean(axis=1))
    np.testing.assert_array_equal(
        np.percentile(bootstrap, [2.5, 97.5]), report["interval_pp"]
    )
    assert report["truncation_bounds_pp"] == [report["interaction_pp"]] * 2
    print(
        "Verified source and evidence hashes, 3072 assignments, 12 cells, release geometry and paired interval."
    )


if __name__ == "__main__":
    verify()
