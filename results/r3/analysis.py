"""Read-only census checks and conditional whole-physical-ID inference."""

from collections import Counter
from itertools import product
import numpy as np
from results.shot_accuracy_v1.pilot import summarize_cell
from results.reactive_release_v1.pilot import release_summary
from football_rl.r3_aim import targets


def histogram(rows, grid):
    return [
        sum(1 for r in rows if r["shot"] and r["release"]["intended_y"] == y)
        for y in grid
    ]


def calibration(rows, keepers, grid):
    output = {}
    for k in keepers:
        group = [r for r in rows if r["keeper"] == k]
        counts = histogram(group, grid)
        n = sum(counts)
        assert n == sum(r["shot"] for r in group)
        output[k] = dict(
            counts=counts,
            releases=n,
            assigned=len(group),
            uniform_fallback=n == 0,
            probabilities=[x / n for x in counts] if n else [0.2] * 5,
        )
    return output


def paired(values, reg, study):
    v = np.asarray(values)
    rng = np.random.Generator(np.random.PCG64(reg[study]["bootstrap_seed"]))
    samples = []
    for i in range(0, reg["bootstrap_draws"], 200):
        samples.extend(
            100
            * rng.choice(v, (min(200, reg["bootstrap_draws"] - i), len(v))).mean(axis=1)
        )
    return dict(
        pp=100 * v.mean(),
        ci=np.percentile(samples, [2.5, 97.5]).tolist(),
        n=len(v),
        positive=int((v > 0).sum()),
        negative=int((v < 0).sum()),
        equal=int((v == 0).sum()),
    )


def checked(rows, expected):
    assert len(rows) == len(expected)
    for r, key in zip(rows, expected, strict=True):
        assert (r["scenario_id"], r["keeper"], r["arm"], r["sigma_degrees"]) == key
        assert 1 <= r["steps"] <= 160 and r["base_reward"] == {
            "goal": -1,
            "truncated": 0,
        }.get(r["outcome"], 1)
        assert r["shot"] == (r["release"] is not None) == (r["shot_fixed"] is not None)
        if r["shot"] and r["outcome"] != "save":
            assert r["shot_fixed"]["outcome"] == r["outcome"]
    return {key: r for key, r in zip(expected, rows, strict=True)}


def analyze_a(reg, cfg, cal, rows):
    spec = reg["a"]
    ids = range(*spec["assessment"])
    index = checked(rows, list(product(ids, spec["keepers"], spec["arms"], [0])))
    checked(
        cal,
        list(product(range(*spec["calibration"]), spec["keepers"], ["adaptive"], [0])),
    )
    grid = targets(cfg)
    fitted = calibration(cal, spec["keepers"], grid)
    cells = {}
    comparisons = {}
    for k in spec["keepers"]:
        groups = {a: [index[i, k, a, 0] for i in ids] for a in spec["arms"]}
        for block in zip(*groups.values()):
            assert (
                len({(r["prefix"][-1], len(r["prefix"]), r["shot"]) for r in block})
                == 1
            )
            assert all(r["scenario"] == block[0]["scenario"] for r in block)
            if not block[0]["shot"]:
                assert all(
                    (r["outcome"], r["time"], r["ball_x"], r["ball_y"])
                    == tuple(
                        block[0][x] for x in ("outcome", "time", "ball_x", "ball_y")
                    )
                    for r in block
                )
        cells[k] = {}
        for a, g in groups.items():
            releases = [r for r in g if r["shot"]]
            cells[k][a] = dict(
                **summarize_cell(g),
                aim_counts=histogram(g, grid) if a != "direct" else None,
                mean_target_y=(
                    float(np.mean([r["release"]["intended_y"] for r in releases]))
                    if releases
                    else None
                ),
                mean_static_distance=(
                    float(np.mean([r["static_distance"] for r in releases]))
                    if releases
                    else None
                ),
                mean_swept_distance=(
                    float(np.mean([r["swept_distance"] for r in releases]))
                    if releases
                    else None
                ),
            )
        comparisons[k] = {
            arm: paired(
                [
                    int(x["base_reward"] == 1) - int(y["base_reward"] == 1)
                    for x, y in zip(groups["adaptive"], groups[arm])
                ],
                reg,
                "a",
            )
            for arm in ("matched", "uniform", "direct")
        }
        h1, h2 = (np.array(cells[k][a]["aim_counts"]) for a in ("adaptive", "matched"))
        cells[k]["marginal_tv"] = (
            float(np.abs(h1 - h2).sum() / (2 * h1.sum())) if h1.sum() else None
        )
    return dict(
        primary=comparisons["rush"]["matched"],
        adaptive_minus=comparisons,
        cells=cells,
        calibration=fitted,
    )


def analyze_b(reg, rows):
    spec = reg["b"]
    ids = range(*spec["assessment"])
    idx = checked(
        rows, list(product(ids, spec["keepers"], spec["timings"], spec["degrees"]))
    )
    cells = {}
    for i in ids:
        common_z = set()
        for k in spec["keepers"]:
            for t in spec["timings"]:
                x, y = (idx[i, k, t, d] for d in (0, 4))
                assert (
                    x["prefix"] == y["prefix"]
                    and x["release_reason"] == y["release_reason"]
                )
                if y["shot"]:
                    common_z.add(y["release"]["z"])
            f, r = (idx[i, k, t, 0] for t in spec["timings"])
            n = min(len(f["prefix"]), len(r["prefix"]))
            assert f["prefix"][:n] == r["prefix"][:n]
            if r["release_reason"] != "pressure":
                assert f["prefix"] == r["prefix"] and f["outcome"] == r["outcome"]
        assert len(common_z) <= 1
    for k, t, d in product(spec["keepers"], spec["timings"], spec["degrees"]):
        cells[f"{k}/{t}/{d}"] = release_summary([idx[i, k, t, d] for i in ids])
    results = {}
    seeds = sorted({a["seed"] for a in spec["actors"]})
    for metric in ("active", "prevention"):

        def values(k, t, d):
            g = [idx[i, k, t, d] for i in ids]
            return np.array(
                [
                    int(
                        r["detail"] in ("pre_release_interception", "on_target_save")
                        if metric == "active"
                        else r["base_reward"] == 1
                    )
                    for r in g
                ]
            )

        def contrasts(g):
            a = g["reactive", 0] - g["fixed", 0]
            b = g["reactive", 4] - g["fixed", 4]
            return {
                key: paired(v, reg, "b")
                for key, v in [
                    ("timing_at_0", a),
                    ("timing_at_4", b),
                    ("three_way", b - a),
                ]
            }

        gaps = {}
        heur = {}
        pairs = {}
        for t, d in product(spec["timings"], spec["degrees"]):
            diffs = [
                values(f"{s}/demo", t, d) - values(f"{s}/control", t, d) for s in seeds
            ]
            pairs[f"{t}/{d}"] = [100 * x.mean() for x in diffs]
            gaps[t, d] = np.mean(diffs, axis=0)
            heur[t, d] = values("rush", t, d) - values("angle", t, d)
        results[metric] = dict(
            panel=contrasts(gaps),
            heuristic=contrasts(heur),
            pair_gaps_pp=pairs,
            panel_gaps_pp={f"{t}/{d}": 100 * v.mean() for (t, d), v in gaps.items()},
        )
    return dict(
        primary=results["active"]["panel"]["timing_at_0"],
        contrasts=results,
        cells=cells,
    )
