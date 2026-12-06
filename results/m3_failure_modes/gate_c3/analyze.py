"""C3 geometry, encounter summaries and paired physical-start bootstrap."""

from collections import Counter
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fresh_batch/r1a"))
import bounds


def require(condition, message):
    if not condition:
        raise ValueError(message)


def summarize(rows, pitch):
    """Each row ends at the actual simulator endpoint, including fractional terminals."""
    require(0 < len(rows) <= 160, "episode length")
    pre_time = wall = retreat = pursuit = streak = longest = advance = closing = 0.0
    free_accel_sum = 0.0
    pursuit_distance = 0.0
    capped = saturated = radial = 0
    path = [rows[0]["before"]["ball"]]
    initial = rows[0]["before"]
    gap = np.linalg.norm(np.subtract(initial["ball"], initial["keeper"]))
    release = None
    for index, row in enumerate(rows):
        a, b = row["before"], row["after"]
        require(
            row["step"] == index + 1 and (not index or a == rows[index - 1]["after"]),
            "trace discontinuity",
        )
        require((row["outcome"] == "ongoing") == (index < len(rows) - 1), "terminal placement")
        dt = b["time"] - a["time"]
        require(
            0 <= row["fraction"] <= 1 and abs(dt - pitch.dt * row["fraction"]) < 1e-9,
            "event duration",
        )
        r = np.subtract(a["ball"], a["keeper"])
        k0, k1 = np.array(a["keeper"]), np.array(b["keeper"])
        requested = (
            np.linalg.norm(pitch.keeper_speed * np.array(row["effective"]) - a["keeper_v"])
            / pitch.dt
        )
        free_accel_sum += min(pitch.keeper_accel, requested)
        capped += requested >= pitch.keeper_accel
        saturated += max(abs(v) for v in row["submitted"]) >= 0.99
        radial += np.linalg.norm(np.clip(row["submitted"], -1, 1)) > 1
        if b["shot"]:
            if not a["shot"]:
                require(release is None, "second release")
                release = a
            continue
        require(not a["shot"], "phase reversal")
        r1 = np.subtract(b["ball"], k1)
        gap = min(gap, float(bounds.swept(r, r1 - r)[0]))
        path.append(b["ball"])
        if not dt:
            continue
        length = np.linalg.norm(r)
        speed = float((k1 - k0) @ r / (dt * length)) if length else 0.0
        pre_time += dt
        advance += dt * speed
        closing += length - np.linalg.norm(r1)
        retreat += dt * (speed < 0)
        pursuit += dt * (speed >= 1)
        pursuit_distance += dt * speed if speed >= 1 else 0.0
        streak = streak + dt if speed >= 1 else 0.0
        longest = max(longest, streak)
        # Under the model's linear segment convention only a whole edge-parallel
        # interval has positive duration on a wall. Arrival at its endpoint has zero.
        on_wall = ((k0 == bounds.LOW) & (k1 == bounds.LOW)) | (
            (k0 == bounds.HIGH) & (k1 == bounds.HIGH)
        )
        wall += dt * bool(on_wall.any())
    outcome = rows[-1]["outcome"]
    require(outcome in ("save", "goal", "miss", "interception"), "unexpected outcome")
    require(pre_time > 0, "frozen start must have a possession interval")
    return (
        dict(
            gap_m=float(gap),
            approach_mps=advance / pre_time,
            closing_mps=float(closing / pre_time),
            pursuit_s=pursuit,
            longest_pursuit_s=longest,
            retreat_s=retreat,
            wall_fraction=wall / pre_time,
            pursuit_speed_mps=pursuit_distance / pursuit if pursuit else None,
            free_acceleration_mps2=float(free_accel_sum / len(rows)),
            pre_release_s=pre_time,
            radial_fraction=radial / len(rows),
            box_saturation=saturated / len(rows),
            acceleration_cap=float(capped / len(rows)),
            interception=int(outcome == "interception"),
            prevention=int(outcome != "goal"),
            outcome=outcome,
            steps=len(rows),
            release_state=release,
        ),
        path,
    )


def opportunity(summary, path):
    if summary["interception"]:
        return dict(rush=True, classification="feasible", lower=None, upper=None)
    require(summary["release_state"] is not None and len(path) >= 2, "incomplete Rush reference")
    lower, upper, _, _ = bounds.possession(path)
    return dict(rush=False, classification=bounds.status(lower, upper), lower=lower, upper=upper)


def analyze(records, starts, seeds, reps, registration, draws=20000):
    keys = [
        (sid, s, r, law)
        for sid in starts
        for s in seeds
        for r in range(reps)
        for law in ("white", "ar1")
    ]
    require(
        Counter((x["sid"], x["seed"], x["rep"], x["law"]) for x in records) == Counter(keys),
        "missing, duplicate or unassigned policy encounter",
    )
    by_key = {(x["sid"], x["seed"], x["rep"], x["law"]): x for x in records}
    results = {}
    rng = np.random.default_rng(registration["bootstrap_seed"])
    id_index = np.arange(len(starts))
    groups = [id_index[np.array(starts) % 2 == k] for k in (0, 1)]
    indices = np.concatenate([rng.choice(g, (draws, len(g)), replace=True) for g in groups], axis=1)
    for metric in (
        "gap_m",
        "approach_mps",
        "closing_mps",
        "pursuit_s",
        "longest_pursuit_s",
        "retreat_s",
        "wall_fraction",
        "free_acceleration_mps2",
        "radial_fraction",
        "box_saturation",
        "acceleration_cap",
        "interception",
        "prevention",
    ):
        values = np.array([by_key[k][metric] for k in keys]).reshape(
            len(starts), len(seeds), reps, 2
        )
        # Replicates share physical starts. Preserve the entire fixture/replicate block.
        diff = (values[..., 1] - values[..., 0]).mean(axis=2)
        fixture_boot = diff[indices].mean(axis=1)

        def estimate(point, boot):
            return dict(delta=float(point), ci95=np.quantile(boot, [0.025, 0.975]).tolist())

        results[metric] = dict(
            pooled=estimate(diff.mean(), fixture_boot.mean(axis=1)),
            fixtures={
                str(s): estimate(diff[:, j].mean(), fixture_boot[:, j]) for j, s in enumerate(seeds)
            },
            arm_means=values.mean(axis=(0, 1, 2)).tolist(),
        )
    delta = lambda name: results[name]["pooled"]["delta"]
    rule = registration["screen"]
    tests = dict(
        gap=delta("gap_m") <= -rule["min_gap_reduction_m"],
        retreat=delta("retreat_s") <= rule["max_added_retreat_s"],
        wall=delta("wall_fraction") <= rule["max_added_wall_fraction"],
        prevention=delta("prevention") >= -rule["max_prevention_loss"],
    )
    subsets = {}
    for name, select in [
        ("rush_witness", lambda r: r["reference"]["rush"]),
        ("reference_feasible", lambda r: r["reference"]["classification"] == "feasible"),
    ]:
        selected = [x for x in records if select(x)]
        subsets[name] = dict(starts=len({x["sid"] for x in selected}), fixtures={})
        for s in seeds:
            per_arm = [
                [x for x in selected if x["seed"] == s and x["law"] == law]
                for law in ("white", "ar1")
            ]
            subsets[name]["fixtures"][str(s)] = {
                metric: [
                    float(np.mean([x[metric] for x in arm])) if arm else None for arm in per_arm
                ]
                for metric in ("interception", "gap_m")
            }
    release = {}
    for seed in seeds:
        release[str(seed)] = {}
        for law in ("white", "ar1"):
            arm = [x for x in records if x["seed"] == seed and x["law"] == law]
            states = [x["release_state"] for x in arm if x["release_state"] is not None]
            speeds = [x["pursuit_speed_mps"] for x in arm if x["pursuit_speed_mps"] is not None]
            release[str(seed)][law] = dict(
                assigned=len(arm),
                released=len(states),
                pursuit_encounters=len(speeds),
                mean_pursuit_speed_mps=float(np.mean(speeds)) if speeds else None,
                mean_release_keeper_xy=(
                    np.mean([s["keeper"] for s in states], axis=0).tolist() if states else None
                ),
                mean_release_keeper_vxy=(
                    np.mean([s["keeper_v"] for s in states], axis=0).tolist() if states else None
                ),
            )
    return dict(
        contrasts=results,
        opportunities=subsets,
        conditional_descriptives=release,
        screen_components=tests,
        screen_pass=all(tests.values()),
    )
