"""Run as a module from the repository root. Default operation prints the registration."""

import argparse
from collections import defaultdict
from itertools import product
import json
import os
from pathlib import Path
import signal
import time

import numpy as np

from football_rl.config import PitchConfig
from football_rl.evaluation import positioning_keeper, stationary
from football_rl.reactive_release import LOOKAHEAD, MAX_DEPTH, ReactiveReleaseEnv
from results.shot_accuracy_v1.pilot import PREVENTED, check_pairing, summarize_cell


ROOT = Path(__file__).resolve().parents[2]
REG = json.loads((ROOT / "configs/reactive_release_v1.json").read_text())


def assignments(reg):
    return product(
        range(*reg["adaptive_ids_half_open"]),
        reg["timing"],
        reg["sigma_degrees"],
        reg["keeper"],
    )


def release_summary(rows):
    released = [r for r in rows if r["shot"]]
    triggered = [r for r in released if r["release_reason"] == "pressure"]

    def locations(group):
        if not group:
            return None

        def mean(values):
            return np.mean(values, axis=0).tolist()

        return dict(
            depth_m=mean([r["release_depth"] for r in group]),
            time_s=mean([r["release"]["time"] for r in group]),
            ball_xy=mean([r["release"]["origin"] for r in group]),
            keeper_xy=mean([r["release"]["keeper"] for r in group]),
            ball_vxy=mean([r["incoming_ball_v"] for r in group]),
            keeper_vxy=mean([r["release"]["keeper_v"] for r in group]),
        )

    return dict(
        **summarize_cell(rows),
        pressure=len(triggered),
        mandatory=len(released) - len(triggered),
        pressure_per_assigned=len(triggered) / len(rows),
        pressure_per_release=len(triggered) / len(released) if released else None,
        release_means=locations(released),
        pressure_release_means=locations(triggered),
    )


def analyze(rows, reg):
    indexed, groups, draws = {}, defaultdict(list), {}
    for row in rows:
        sid, timing, deg, keeper = (
            row[k] for k in ("scenario_id", "timing", "sigma_degrees", "keeper")
        )
        key = sid, timing, deg, keeper
        if key in indexed or row["opponent_id"] != "adaptive":
            raise ValueError("Duplicate assignment or unexpected opponent")
        indexed[key] = row
        groups[timing, deg, keeper].append(row)
        if row["shot"] and deg:
            z = row["release"]["z"]
            if draws.setdefault(sid, z) != z:
                raise ValueError("Shot noise differs within a physical start")
    if set(indexed) != set(assignments(reg)):
        raise ValueError("Incomplete or unexpected assignments")
    for timing in reg["timing"]:
        check_pairing([r for r in rows if r["timing"] == timing])
    for sid, timing, degree, keeper in indexed:
        row = indexed[sid, timing, degree, keeper]
        other = indexed[sid, timing, 0, keeper]
        if any(
            row[k] != other[k]
            for k in (
                "release_reason",
                "trigger_ttc",
                "incoming_ball_v",
                "release_depth",
            )
        ):
            raise ValueError("Release decision depends on unobserved error")
    gaps = {}
    for timing in reg["timing"]:
        gaps[timing] = {}
        for degree in reg["sigma_degrees"]:
            rush, angle = (groups[timing, degree, k] for k in ("rush", "angle"))
            gaps[timing][degree] = (
                100
                * (
                    sum(r["detail"] in PREVENTED for r in rush)
                    - sum(r["detail"] in PREVENTED for r in angle)
                )
                / len(rush)
            )
    effects, low, high = [], [], []
    for sid in range(*reg["adaptive_ids_half_open"]):
        effect = lower = upper = 0
        for timing, degree, keeper in product(
            reg["timing"], reg["sigma_degrees"], ("rush", "angle")
        ):
            sign = (
                (1 if timing == "reactive" else -1)
                * (1 if degree == 4 else -1)
                * (1 if keeper == "rush" else -1)
            )
            detail = indexed[sid, timing, degree, keeper]["detail"]
            effect += sign * (detail in PREVENTED)
            if detail == "truncated":
                lower += min(0, sign)
                upper += max(0, sign)
        effects.append(effect)
        low.append(effect + lower)
        high.append(effect + upper)
    rng = np.random.Generator(np.random.PCG64(reg["bootstrap_seed"]))
    values = np.asarray(effects)
    samples = []
    for start in range(0, reg["bootstrap_draws"], 128):
        size = min(128, reg["bootstrap_draws"] - start)
        samples.extend(100 * rng.choice(values, size=(size, len(values))).mean(axis=1))
    return dict(
        gap_pp=gaps,
        noise_effect_on_gap_pp={t: g[4] - g[0] for t, g in gaps.items()},
        interaction_pp=100 * values.mean(),
        interval_pp=np.percentile(samples, [2.5, 97.5]).tolist(),
        truncation_bounds_pp=[100 * np.mean(low), 100 * np.mean(high)],
        id_effect_counts={int(v): effects.count(v) for v in sorted(set(effects))},
        cells=[
            dict(timing=t, sigma_degrees=d, keeper=k, **release_summary(group))
            for (t, d, k), group in sorted(groups.items())
        ],
    )


def execute(reg, output):
    limits = reg["limits"]
    if any(
        os.getenv(k) != "1"
        for k in (
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        )
    ):
        raise ValueError("Set numerical thread limits to one before launch")
    if (MAX_DEPTH, LOOKAHEAD) != (reg["max_depth_m"], reg["lookahead_s"]):
        raise ValueError("Registered geometry mismatch")
    plan = list(assignments(reg))
    if len(set(plan)) != len(plan) or len(plan) != limits["encounters"]:
        raise ValueError("Invalid allocation")
    cfg = PitchConfig(**json.loads((ROOT / reg["pitch_source"]).read_text())["pitch"])
    policies = {k: positioning_keeper(cfg, k) for k in ("rush", "angle")}
    policies["no_contact"] = stationary
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    started = steps = completed = 0
    key = None
    try:
        with (output / "encounters.jsonl").open("xb") as f:
            for key in plan:
                sid, timing, degree, keeper = key
                env = ReactiveReleaseEnv(
                    cfg,
                    timing=timing,
                    sigma_degrees=degree,
                    contact_enabled=keeper != "no_contact",
                )
                started += 1
                obs, _ = env.reset(options={"scenario_id": sid})
                for _ in range(limits["steps_per_start"]):
                    if steps >= limits["total_steps"]:
                        raise RuntimeError("Step limit")
                    action = policies[keeper](obs)
                    steps += 1
                    obs, _, done, trunc, info = env.step(action)
                    if done or trunc:
                        break
                else:
                    raise RuntimeError("Unresolved horizon")
                line = (
                    json.dumps(
                        dict(keeper=keeper, **env.terminal_record(info)),
                        allow_nan=False,
                    )
                    + "\n"
                ).encode()
                if f.tell() + len(line) > limits["trace_bytes"]:
                    raise RuntimeError("Trace limit")
                f.write(line)
                completed += 1
        rows = [
            json.loads(line)
            for line in (output / "encounters.jsonl").read_text().splitlines()
        ]
        summary = analyze(rows, reg)
        summary.update(
            steps=steps, encounters=completed, seconds=time.monotonic() - start
        )
        tmp = output / "summary.pending.json"
        tmp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        tmp.replace(output / "summary.json")
    except BaseException as exc:
        receipt = dict(
            error=repr(exc),
            assignment=key,
            resets_charged=started,
            step_calls_charged=steps,
            completed_rows=completed,
            seconds=time.monotonic() - start,
        )
        (output / "interruption.json").write_text(json.dumps(receipt, indent=2) + "\n")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute-approved-pilot", action="store_true")
    if parser.parse_args().execute_approved_pilot:

        def timeout(*_):
            raise TimeoutError("Registered wall-clock limit")

        signal.signal(signal.SIGALRM, timeout)
        signal.alarm(REG["limits"]["seconds"])
        execute(REG, ROOT / "artifacts/reactive_release_v1")
    else:
        print(json.dumps(REG, indent=2))
