"""Fixed-panel analysis of complete paired physical-start ledgers."""

from collections import defaultdict
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shot_accuracy_v1"))
from pilot import DETAILS, PREVENTED, check_pairing, summarize_cell

METRICS = ("prevention", "active_defense", *DETAILS, "shot_fixed_goals_saved")


def assignments(reg):
    keepers = [f"{a['seed']}/{a['arm']}" for a in reg["actors"]] + reg["references"]
    for opponent, bounds in reg["opponents"].items():
        for sid in range(*bounds):
            for keeper in keepers:
                for degree in reg["degrees"]:
                    yield opponent, sid, keeper, degree


def indicators(row):
    detail = row["detail"]
    fixed = row["shot_fixed"]
    return [
        detail in PREVENTED,
        detail in DETAILS[:2],
        *(detail == k for k in DETAILS),
        row["outcome"] == "save" and fixed["outcome"] == "goal",
    ]


def analyze(rows, reg):
    expected = set(assignments(reg))
    cells = defaultdict(list)
    for row in rows:
        key = tuple(
            row[k] for k in ("opponent_id", "scenario_id", "keeper", "sigma_degrees")
        )
        if key not in expected:
            raise ValueError(f"Unexpected or duplicate assignment {key}")
        expected.remove(key)
        cells[key[0], key[2], key[3]].append(row)
    if expected:
        raise ValueError("Incomplete assignment set")
    check_pairing(rows)
    for group in cells.values():
        group.sort(key=lambda r: r["scenario_id"])
    out = dict(cells=[], contrasts={})
    seeds = sorted({a["seed"] for a in reg["actors"]})
    for opponent, bounds in reg["opponents"].items():
        values = {}
        for (opp, keeper, degree), group in cells.items():
            if opp != opponent:
                continue
            if degree == 4:
                matched = cells[opp, keeper, 0]
                if any(
                    a["prefix"] != b["prefix"]
                    for a, b in zip(matched, group, strict=True)
                ):
                    raise ValueError("Pre-release path or action mismatch")
            if keeper == "no_contact" and any(
                r["detail"] in DETAILS[:3] for r in group
            ):
                raise ValueError("Contact-disabled reference made contact")
            values[keeper, degree] = np.array(
                [indicators(r) for r in group], dtype=float
            )
            out["cells"].append(
                dict(
                    opponent=opp, keeper=keeper, degrees=degree, **summarize_cell(group)
                )
            )
        panels = {}
        for label, first, second in [
            *((str(s), f"{s}/demo", f"{s}/control") for s in seeds),
            ("rush_minus_angle", "rush", "angle"),
        ]:
            gains = [values[first, d] - values[second, d] for d in (0, 4)]
            panels[label] = np.stack([*gains, gains[1] - gains[0]], axis=1)
        panels["equal_pair"] = np.mean([panels[str(s)] for s in seeds], axis=0)
        n = bounds[1] - bounds[0]
        # Each multinomial count vector is a resample of n whole starts.
        boot = reg["bootstrap"]
        rng = np.random.Generator(np.random.PCG64(boot["seed"]))
        weights = rng.multinomial(n, np.full(n, 1 / n), size=boot["draws"]) / n
        for label, panel in panels.items():
            ci = np.percentile(
                weights @ panel.reshape(n, -1) * 100,
                boot["percentiles"],
                axis=0,
                method="linear",
            ).reshape(2, 3, len(METRICS))
            estimates = 100 * panel.mean(axis=0)
            report = {}
            for j, contrast in enumerate(
                ("gain_0", "gain_4", "difference_in_differences")
            ):
                report[contrast] = {
                    metric: dict(
                        estimate_pp=estimates[j, k],
                        ci95_pp=ci[:, j, k].tolist(),
                        constant_across_starts=bool(np.ptp(panel[:, j, k]) == 0),
                    )
                    for k, metric in enumerate(METRICS)
                }
            out["contrasts"][f"{opponent}/{label}"] = report
    # Each unknown terminal prevention indicator can independently take 0 or 1.
    bounds = reg["opponents"]["adaptive"]
    denominator = len(seeds) * (bounds[1] - bounds[0])
    missing = {-1: 0, 1: 0}
    for seed in seeds:
        for arm, degree, sign in (
            ("demo", 4, 1),
            ("control", 4, -1),
            ("demo", 0, -1),
            ("control", 0, 1),
        ):
            group = cells["adaptive", f"{seed}/{arm}", degree]
            missing[sign] += sum(r["detail"] == "truncated" for r in group)
    out["primary"] = out["contrasts"]["adaptive/equal_pair"][
        "difference_in_differences"
    ]["prevention"]
    point = out["primary"]["estimate_pp"]
    out["primary"]["unknown_truncation_bounds_pp"] = [
        point - 100 * missing[-1] / denominator,
        point + 100 * missing[1] / denominator,
    ]
    return out
