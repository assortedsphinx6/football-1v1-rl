"""Offline R3 evidence verification. No simulator, actor or registration analysis imports."""

from collections import Counter
import gzip
from hashlib import sha256
from itertools import product
import json
from math import atan2, hypot, radians, tan
from pathlib import Path
from statistics import NormalDist
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REG = json.loads((ROOT / "configs/r3.json").read_bytes())
SEAL = json.loads((HERE / "seal.json").read_bytes())
PIN = "d59ae2b7c81f7f409adac72fc4e825405665911b"
GRID = np.linspace(-3.4, 3.4, 5)
DETAILS = (
    "pre_release_interception",
    "on_target_save",
    "off_target_contact",
    "natural_miss",
    "goal",
    "truncated",
)


def equal(x, y):
    np.testing.assert_allclose(x, y, atol=1e-11, rtol=0)


def check_contrast(v, reported, study):
    v = np.asarray(v)
    assert reported["n"] == len(v)
    equal(reported["pp"], 100 * v.mean())
    # Draw indices, preserving the complete matched ID and all of its assignments.
    rng = np.random.default_rng(REG[study]["bootstrap_seed"])
    draws = np.concatenate(
        [
            v[rng.integers(len(v), size=(100, len(v)))].mean(axis=1)
            for _ in range(REG["bootstrap_draws"] // 100)
        ]
    )
    equal(reported["ci"], np.quantile(draws, [0.025, 0.975]) * 100)
    assert [reported[k] for k in ("positive", "negative", "equal")] == [
        int((v > 0).sum()),
        int((v < 0).sum()),
        int((v == 0).sum()),
    ]


def geometry(r, fit, study):
    sid, k, rel = r["scenario_id"], r["keeper"], r["release"]
    assert bool(rel) == r["shot"] == bool(r["shot_fixed"])
    assert 1 <= len(r["prefix"]) <= r["steps"] <= 160
    assert all(len(d) == 64 for d in r["prefix"])
    if not rel:
        assert r["detail"] in (DETAILS[0], "truncated") and r["on_target"] is None
        return
    bx, by = rel["origin"]
    kx, ky = rel["keeper"]
    dep = 25 - bx
    assert dep > 0 and len(r["prefix"]) == rel["steps"] + 1

    def segment_distance(y):
        dy = y - by
        fraction = min(1, max(0, ((kx - bx) * dep + (ky - by) * dy) / (dep**2 + dy**2)))
        return hypot(kx - bx - fraction * dep, ky - by - fraction * dy)

    intended = rel["intended_y"]
    if study == "b" or r["arm"] == "adaptive":
        score = [segment_distance(y) ** 2 for y in GRID]
        tied = [y for y, s in zip(GRID, score) if s >= max(score) - 1e-12]
        assert intended == tied[0 if r["scenario"]["target_y"] < 0 else -1]
    elif r["arm"] == "direct":
        assert intended == r["scenario"]["target_y"]
    else:
        p = fit[k]["probabilities"] if r["arm"] == "matched" else [0.2] * 5
        u = np.random.default_rng([sid, REG["a"]["uniform_tag"]]).random()
        assert intended == GRID[min(4, sum(bound <= u for bound in np.cumsum(p)))]
    realized = rel["realized_y"]
    equal(r["static_distance"], segment_distance(realized))
    assert r["swept_distance"] >= 0
    if r["sigma_degrees"]:
        normal = NormalDist()
        u = np.random.default_rng([sid, 0x53415631]).random()
        z = normal.inv_cdf(normal.cdf(-3) + (normal.cdf(3) - normal.cdf(-3)) * u)
        equal(rel["z"], z)
        equal(realized, by + dep * tan(atan2(intended - by, dep) + radians(4) * z))
    else:
        assert intended == realized and rel["z"] is None
    vx, vy = r["velocity"]
    equal(hypot(vx, vy), r["scenario"]["shot_speed"])
    assert vx > 0 and r["on_target"] == (abs(realized) < 3.66)
    # The simulator's shot-fixed counterfactual follows only the released ball.
    t_goal = dep / vx
    t_side = ((12 if vy > 0 else -12) - by) / vy if vy else float("inf")
    dt = min(t_goal, t_side, 8 - rel["time"])
    counter = "goal" if dt == t_goal and abs(realized) < 3.66 else "miss"
    if 8 - rel["time"] < min(t_side, t_goal):
        counter = "truncated"
    assert r["shot_fixed"]["outcome"] == counter
    equal(r["shot_fixed"]["time"], rel["time"] + dt)
    equal(r["shot_fixed"]["point"], [bx + dt * vx, by + dt * vy])
    if r["outcome"] == "save":
        assert r["detail"] == DETAILS[1 if abs(realized) < 3.66 else 2]
        equal(r["swept_distance"], 0.7)
    else:
        assert r["outcome"] == counter
    if study == "b":
        mandatory = dep <= r["scenario"]["release_distance"] or rel["time"] >= 5
        assert r["release_reason"] == ("mandatory" if mandatory else "pressure")
        if not mandatory:
            assert r["arm"] == "reactive" and 0 < dep <= 14
            px, py = bx - kx, by - ky
            dx, dy = np.asarray(r["incoming_ball_v"]) - rel["keeper_v"]
            speed_sq = dx * dx + dy * dy
            projection = -(px * dx + py * dy)
            assert speed_sq > 0 and projection > 0
            disc = projection**2 - speed_sq * (px * px + py * py - 0.7**2)
            first = (projection - np.sqrt(max(0, disc))) / speed_sq
            assert disc >= -1e-10 and 0 < first <= 0.5 + 1e-12
            equal(first, r["trigger_ttc"])


def checked_cells(groups, summaries):
    for key, rows in groups.items():
        s = summaries[key]
        counts = Counter(r["detail"] for r in rows)
        assert (
            all(counts[d] == s[d] for d in DETAILS)
            and sum(counts.values()) == len(rows) == s["assigned"]
        )
        active = counts[DETAILS[0]] + counts[DETAILS[1]]
        equal(s["active_defense_per_assigned"], active / len(rows))
        equal(
            s["prevention_all_assigned"],
            sum(counts[d] for d in DETAILS[:4]) / len(rows),
        )
        assert s["shot_fixed_goals_saved"] == sum(
            r["outcome"] == "save" and r["shot_fixed"]["outcome"] == "goal"
            for r in rows
        )
        assert s["releases"] == sum(r["shot"] for r in rows)
        shots = [r for r in rows if r["shot"]]
        if "aim_counts" in s and shots:
            if s["aim_counts"] is not None:
                assert s["aim_counts"] == [
                    sum(r["release"]["intended_y"] == y for r in shots) for y in GRID
                ]
            equal(
                s["mean_static_distance"],
                np.mean([r["static_distance"] for r in shots]),
            )
            equal(
                s["mean_swept_distance"], np.mean([r["swept_distance"] for r in shots])
            )
        if "pressure" in s:
            for label, group in (
                ("release_means", shots),
                (
                    "pressure_release_means",
                    [r for r in shots if r["release_reason"] == "pressure"],
                ),
            ):
                if not group:
                    assert s[label] is None
                    continue
                for field, source in (
                    ("time_s", "time"),
                    ("ball_xy", "origin"),
                    ("keeper_xy", "keeper"),
                    ("keeper_vxy", "keeper_v"),
                ):
                    equal(
                        s[label][field],
                        np.mean([r["release"][source] for r in group], axis=0),
                    )
                equal(
                    s[label]["depth_m"],
                    np.mean([25 - r["release"]["origin"][0] for r in group]),
                )
                equal(
                    s[label]["ball_vxy"],
                    np.mean([r["incoming_ball_v"] for r in group], axis=0),
                )
            assert s["pressure"] == sum(r["release_reason"] == "pressure" for r in rows)


def audit(study):
    spec = REG[study]
    folder = HERE / "empirical" / study
    read = lambda name: json.loads((folder / name).read_bytes())
    complete, entry, summary = map(
        read, ["complete.json", "entry.json", "summary.json"]
    )
    invoke = [
        json.loads(x) for x in (folder / "invocation.jsonl").read_text().splitlines()
    ]
    digest = lambda x: sha256(x).hexdigest()
    assert (
        invoke[0]["seal"] == entry["seal"] == digest((HERE / "seal.json").read_bytes())
    )
    assert all(digest((ROOT / f).read_bytes()) == h for f, h in SEAL["files"].items())
    assert invoke[0]["source"] == PIN and [x["event"] for x in invoke] == [
        "start",
        "exit",
    ]
    assert (
        invoke[-1]["status"] == 0
        and 0 < complete["elapsed"] < invoke[-1]["elapsed"] <= REG["external_seconds"]
    )
    assert entry["weights"] == complete["weights_after"] and len(entry["weights"]) == 6
    assert (
        entry["versions"] == SEAL["versions"]
        and entry["free_bytes"] >= REG["min_free_disk_bytes"]
        and entry["available_memory"] >= REG["min_available_memory_bytes"]
    )
    assert {"entry.json", "summary.json", "assessment.jsonl"} | (
        {"calibration.jsonl", "frozen_marginals.json"} if study == "a" else set()
    ) == set(complete["files"])
    totals = Counter()
    ledgers = {}
    fit = read("frozen_marginals.json") if study == "a" else {}
    for f, h in complete["files"].items():
        if f.endswith(".jsonl"):
            data = gzip.decompress((folder / (f + ".gz")).read_bytes())
            ledgers[f] = [json.loads(x) for x in data.splitlines()]
            totals["bytes"] += len(data)
        else:
            data = (folder / f).read_bytes()
        assert digest(data) == h
    groups = {}
    for name, rows in ledgers.items():
        calibration = name == "calibration.jsonl"
        stage = "calibration" if calibration else "assessment"
        arms = ["adaptive"] if calibration else spec.get("arms", spec.get("timings"))
        expected = product(
            range(*spec[stage]), spec["keepers"], arms, spec.get("degrees", [0])
        )
        scenarios = {}
        for (sid, k, arm, deg), r in zip(expected, rows, strict=True):
            assert (sid, k, arm, deg) == (
                r["scenario_id"],
                r["keeper"],
                r["arm"],
                r["sigma_degrees"],
            )
            if sid not in scenarios:
                rng = np.random.default_rng(sid)
                scenarios[sid] = dict(
                    start_x=25 - rng.uniform(14, 20),
                    start_y=rng.uniform(-5, 5),
                    dribble_speed=rng.uniform(3, 6),
                    shot_speed=rng.uniform(15, 25),
                    release_distance=rng.uniform(8, 12),
                    target_y=rng.uniform(-3.4, 3.4),
                )
            assert r["scenario"] == scenarios[sid]
            expected_detail = {
                "miss": "natural_miss",
                "interception": "pre_release_interception",
                "save": "on_target_save" if r["on_target"] else "off_target_contact",
            }.get(r["outcome"], r["outcome"])
            assert r["detail"] == expected_detail
            assert r["base_reward"] == (
                -1 if r["detail"] == "goal" else 0 if r["detail"] == "truncated" else 1
            )
            geometry(r, fit, study)
            totals["steps"] += r["steps"]
            totals["completed"] += 1
            if not calibration:
                groups.setdefault((k, arm, deg), []).append(r)
        if calibration:
            for k in spec["keepers"]:
                released = [
                    r["release"]["intended_y"]
                    for r in rows
                    if r["keeper"] == k and r["shot"]
                ]
                cnt = [released.count(y) for y in GRID]
                assert fit[k]["counts"] == cnt and fit[k]["releases"] == len(released)
                equal(
                    fit[k]["probabilities"],
                    np.asarray(cnt) / len(released) if released else [0.2] * 5,
                )
                assert fit[k]["uniform_fallback"] == (not released)
    assert dict(totals) == {k: complete[k] for k in totals}
    assert (
        totals["completed"] == complete["resets"] == spec["encounters"]
        and totals["steps"] <= spec["steps"]
        and totals["bytes"] <= REG["trace_bytes"]
    )

    def values(k, a, d, metric):
        outcomes = DETAILS[:2] if metric == "active" else DETAILS[:4]
        return np.array([int(r["detail"] in outcomes) for r in groups[k, a, d]])

    if study == "a":
        assert summary["calibration"] == fit
        checked_cells(groups, {key: summary["cells"][key[0]][key[1]] for key in groups})
        for k in spec["keepers"]:
            cell = summary["cells"][k]
            n = cell["adaptive"]["releases"]
            if n:
                delta = np.subtract(
                    cell["adaptive"]["aim_counts"], cell["matched"]["aim_counts"]
                )
                equal(sum(abs(delta)) / (2 * n), cell["marginal_tv"])
            for a in ("uniform", "matched", "direct"):
                contrasts = summary["adaptive_minus"][k][a]
                check_contrast(
                    values(k, "adaptive", 0, "prevention")
                    - values(k, a, 0, "prevention"),
                    contrasts,
                    study,
                )
                for x, y in zip(groups[k, "adaptive", 0], groups[k, a, 0], strict=True):
                    assert x["prefix"] == y["prefix"] and x["shot"] == y["shot"]
                    if not x["shot"]:
                        assert all(
                            x[p] == y[p]
                            for p in (
                                "time",
                                "outcome",
                                "keeper_distance",
                                "ball_x",
                                "ball_y",
                                "event_fraction",
                            )
                        )
                    else:
                        assert all(
                            x["release"][p] == y["release"][p]
                            for p in ("time", "origin", "keeper", "keeper_v", "steps")
                        )
        assert summary["primary"] == summary["adaptive_minus"]["rush"]["matched"]
    else:
        checked_cells(
            groups, {key: summary["cells"]["/".join(map(str, key))] for key in groups}
        )
        for k in spec["keepers"]:
            for x, y in zip(
                groups[k, "fixed", 0], groups[k, "reactive", 0], strict=True
            ):
                n = min(len(x["prefix"]), len(y["prefix"]))
                assert x["prefix"][:n] == y["prefix"][:n]
            for t in spec["timings"]:
                for x, y in zip(groups[k, t, 0], groups[k, t, 4], strict=True):
                    assert (
                        x["prefix"] == y["prefix"]
                        and x["release_reason"] == y["release_reason"]
                    )
        for metric, reported in summary["contrasts"].items():
            panel, heuristic = {}, {}
            for t, d in product(spec["timings"], spec["degrees"]):
                seeds = sorted({a["seed"] for a in spec["actors"]})
                diffs = [
                    values(f"{s}/demo", t, d, metric)
                    - values(f"{s}/control", t, d, metric)
                    for s in seeds
                ]
                equal(
                    [100 * v.mean() for v in diffs],
                    reported["pair_gaps_pp"][f"{t}/{d}"],
                )
                panel[t, d] = sum(diffs) / len(seeds)
                equal(100 * panel[t, d].mean(), reported["panel_gaps_pp"][f"{t}/{d}"])
                heuristic[t, d] = values("rush", t, d, metric) - values(
                    "angle", t, d, metric
                )
            for label, gaps in [("panel", panel), ("heuristic", heuristic)]:
                effects = [
                    gaps["reactive", d] - gaps["fixed", d] for d in spec["degrees"]
                ]
                for v, key in zip(
                    [*effects, effects[1] - effects[0]],
                    ["timing_at_0", "timing_at_4", "three_way"],
                    strict=True,
                ):
                    check_contrast(v, reported[label][key], study)
        assert (
            summary["primary"] == summary["contrasts"]["active"]["panel"]["timing_at_0"]
        )
    return dict(
        study=study,
        source=PIN,
        seal=entry["seal"],
        primary=summary["primary"],
        **totals,
        elapsed_external=invoke[-1]["elapsed"],
        complete_sha256=digest((folder / "complete.json").read_bytes()),
        compressed_sha256={
            p.name: digest(p.read_bytes()) for p in sorted(folder.glob("*.gz"))
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python without -O for the assertion-based verifier")
    print(json.dumps([audit(s) for s in sys.argv[1:] or ("a", "b")], indent=2))
