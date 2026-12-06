"""Registered heuristic evaluation. Importing this module never starts encounters."""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import signal
import time

import numpy as np

from football_rl.config import PitchConfig
from football_rl.evaluation import positioning_keeper, stationary
from football_rl.shot_accuracy_env import ShotAccuracyEnv


ROOT = Path(__file__).resolve().parents[2]
REGISTRATION = json.loads((ROOT / "configs/shot_accuracy_v1.json").read_text())
DETAILS = (
    "pre_release_interception",
    "on_target_save",
    "off_target_contact",
    "natural_miss",
    "goal",
    "truncated",
)
PREVENTED = frozenset(DETAILS[:4])


def assignments(reg):
    for opponent, (start, stop) in reg["pilot_intervals"].items():
        for sid in range(start, stop):
            scales = reg["central_degrees"]
            if (
                opponent == "adaptive"
                and sid - start < reg["adaptive_sensitivity_first_ids"]
            ):
                scales = scales + reg["sensitivity_degrees"]
            for scale in scales:
                for keeper in reg["keepers"]:
                    yield opponent, sid, scale, keeper


def summarize_cell(rows):
    counts = Counter(r["detail"] for r in rows)
    if set(counts) - set(DETAILS):
        raise ValueError("Unrecognized terminal classification")
    i, s, c, m, g, t = (counts[k] for k in DETAILS)
    n = len(rows)
    releases = sum(r["shot"] for r in rows)
    on_target = sum(r["on_target"] is True for r in rows)
    resolved_shots = sum(r["shot"] and r["detail"] != "truncated" for r in rows)
    fixed_goals_saved = sum(
        r["outcome"] == "save" and r["shot_fixed"]["outcome"] == "goal" for r in rows
    )

    def ratio(a, b):
        return a / b if b else None

    return dict(
        assigned=n,
        **{k: counts[k] for k in DETAILS},
        releases=releases,
        on_target_releases=on_target,
        on_target_per_release=ratio(on_target, releases),
        prevention_all_assigned=ratio(i + s + c + m, n),
        prevention_resolved=ratio(i + s + c + m, n - t),
        active_defense_per_assigned=ratio(i + s, n),
        on_target_save_rate=ratio(s, s + g),
        on_target_saves_per_resolved_shot=ratio(s, resolved_shots),
        contact_per_resolved_shot=ratio(s + c, resolved_shots),
        shot_fixed_goals_saved=fixed_goals_saved,
        mean_base_reward=ratio(sum(r["base_reward"] for r in rows), n),
    )


def paired_contrast(rows, ids, degrees, bootstrap, materiality):
    """Index a complete, single-opponent group by (id, scale, keeper)."""
    values, missing_lower, missing_upper = [], 0, 0
    for sid in ids:
        signed_cells = (
            (degrees, "rush", 1),
            (degrees, "angle", -1),
            (0, "rush", -1),
            (0, "angle", 1),
        )
        value = 0
        for scale, keeper, sign in signed_cells:
            detail = rows[sid, scale, keeper]["detail"]
            value += sign * (detail in PREVENTED)
            if detail == "truncated":
                missing_lower += min(sign, 0)
                missing_upper += max(sign, 0)
        values.append(value)
    values = np.asarray(values)
    rng = np.random.Generator(np.random.PCG64(bootstrap["seed"]))
    samples = np.empty(bootstrap["draws"])
    for first in range(0, len(samples), 128):
        batch = samples[first : first + 128]
        indices = rng.integers(len(values), size=(len(batch), len(values)))
        batch[:] = 100 * values[indices].mean(axis=1)
    lo, hi = np.percentile(samples, bootstrap["percentiles"], method="linear")
    if np.ptp(values) == 0:
        reading = "degenerate empirical interval"
    elif lo >= materiality:
        reading = "material increase"
    elif hi <= -materiality:
        reading = "material decrease"
    elif lo > -materiality and hi < materiality:
        reading = "within materiality band"
    else:
        reading = "uncertain relative to materiality band"
    return dict(
        ids=len(values),
        estimate_pp=100 * values.mean(),
        interval_pp=[lo, hi],
        truncation_bounds_pp=[
            100 * (values.sum() + d) / len(values)
            for d in (missing_lower, missing_upper)
        ],
        constant_sample=bool(np.ptp(values) == 0),
        interval_reading=reading,
        id_effect_counts={str(v): int(sum(values == v)) for v in range(-2, 3)},
    )


def check_pairing(rows):
    """Catch mismatched random draws or possession prefixes before issuing a result."""
    draws, prefixes = {}, {}
    for row in rows:
        sid, keeper = row["scenario_id"], row["keeper"]
        release = row["release"]
        if release is None:
            prefix = (
                row["outcome"],
                row["steps"],
                row["event_fraction"],
                row["time"],
                row["ball_x"],
                row["ball_y"],
            )
        else:
            prefix = tuple(
                release[k]
                for k in ("origin", "time", "steps", "intended_y", "keeper", "keeper_v")
            )
            if row["sigma_degrees"]:
                z = release["z"]
                if z is None or not -3 <= z <= 3 or draws.setdefault(sid, z) != z:
                    raise ValueError("Unpaired standardized draw")
            elif (
                release["z"] is not None
                or release["intended_y"] != release["realized_y"]
            ):
                raise ValueError("Zero-scale release differs from intended aim")
            if row["outcome"] != "save":
                cf = row["shot_fixed"]
                if (cf["outcome"], cf["time"], tuple(cf["point"])) != (
                    row["outcome"],
                    row["time"],
                    (row["ball_x"], row["ball_y"]),
                ):
                    raise ValueError(
                        "Uncontacted shot disagrees with fixed-shot replay"
                    )
        if prefixes.setdefault((sid, keeper), prefix) != prefix:
            raise ValueError(
                "Release state or pre-release terminal differs across scales"
            )


def analyze(rows, reg):
    expected = set(assignments(reg))
    cells = defaultdict(list)
    lookup = defaultdict(dict)
    for row in rows:
        opp, sid, deg, keeper = (
            row[k] for k in ("opponent_id", "scenario_id", "sigma_degrees", "keeper")
        )
        key = opp, sid, deg, keeper
        if key not in expected:
            raise ValueError(f"Duplicate or unregistered assignment {key}")
        expected.remove(key)
        cells[opp, deg, keeper].append(row)
        lookup[opp][sid, deg, keeper] = row
    if expected:
        raise ValueError(f"Incomplete census: {len(expected)} missing")
    check_pairing(rows)
    contrasts = {}
    for opp, limits in reg["pilot_intervals"].items():
        ids = range(*limits)
        groups = [(4, ids, "all")]
        if opp == "adaptive":
            subset = ids[: reg["adaptive_sensitivity_first_ids"]]
            groups += [(deg, subset, "subset") for deg in (2, 4, 8)]
        for deg, group, label in groups:
            contrasts[f"{opp}/{deg}-0/{label}"] = paired_contrast(
                lookup[opp], group, deg, reg["bootstrap"], reg["materiality_pp"]
            )
    return dict(
        primary=contrasts.pop("adaptive/4-0/all"),
        descriptive_contrasts=contrasts,
        cells=[
            dict(opponent=o, sigma_degrees=d, keeper=k, **summarize_cell(group))
            for (o, d, k), group in sorted(cells.items())
        ],
    )


def run(reg, output):
    start = time.monotonic()
    limits = reg["limits"]
    variables = (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
    )
    if any(os.getenv(var) != "1" for var in variables):
        raise ValueError("Set the registered thread limits before starting Python")
    plan = list(assignments(reg))
    if len(plan) != len(set(plan)) or len(plan) != limits["encounters"]:
        raise ValueError("Invalid assignment census")
    config = PitchConfig(
        **json.loads((ROOT / reg["pitch_source"]).read_text())["pitch"]
    )
    policies = {k: positioning_keeper(config, k) for k in ("rush", "angle")}
    policies["no_contact"] = stationary
    output.mkdir(parents=True, exist_ok=False)
    steps = 0

    def check_time():
        if time.monotonic() - start >= limits["seconds"]:
            raise TimeoutError("Registered wall clock exhausted")

    with (output / "encounters.jsonl").open("xb") as trace:
        for opponent, sid, sigma, keeper in plan:
            check_time()
            env = ShotAccuracyEnv(
                config,
                opponent=opponent,
                contact_enabled=keeper != "no_contact",
                sigma_degrees=sigma,
            )
            obs, _ = env.reset(options={"scenario_id": sid})
            for _ in range(limits["steps_per_encounter"]):
                check_time()
                if steps >= limits["simulator_steps"]:
                    raise RuntimeError("Simulator step cap exhausted")
                obs, _, terminal, truncated, info = env.step(policies[keeper](obs))
                steps += 1
                if terminal or truncated:
                    break
            else:
                raise RuntimeError("Encounter exceeded registered horizon")
            row = dict(keeper=keeper, **env.terminal_record(info))
            line = (json.dumps(row, allow_nan=False) + "\n").encode()
            if trace.tell() + len(line) > limits["trace_bytes"]:
                raise RuntimeError("Trace storage cap exhausted")
            trace.write(line)
    check_time()
    with (output / "encounters.jsonl").open() as trace:
        rows = [json.loads(line) for line in trace]
    result = analyze(rows, reg)
    check_time()
    result.update(
        steps=steps, encounters=len(rows), elapsed_seconds=time.monotonic() - start
    )
    pending = output / "summary.pending.json"
    pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    pending.replace(output / "summary.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--execute-approved-pilot",
        action="store_true",
        help="execute only after explicit empirical release",
    )
    if parser.parse_args().execute_approved_pilot:
        # Wall-clock watchdog includes analysis, bounds any individual slow call on macOS.
        def deadline(*_):
            raise TimeoutError("Registered wall clock exhausted")

        signal.signal(signal.SIGALRM, deadline)
        signal.alarm(REGISTRATION["limits"]["seconds"])
        run(REGISTRATION, ROOT / "artifacts/shot_accuracy_v1")
    else:
        print(json.dumps(REGISTRATION, indent=2))
