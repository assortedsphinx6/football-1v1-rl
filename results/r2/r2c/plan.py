"""Recover R2c planning inputs from saved receipts. No model or simulator imports."""

import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def calculate():
    evidence = {}
    historic = {}
    rates = {}
    for algo in ("ppo", "sac"):
        observations = []
        for seed in range(3):
            path = ROOT / f"results/m3_official/{algo}-s{seed}/run.json"
            raw = path.read_bytes()
            evidence[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
            report = json.loads(raw)
            observations.append(
                {
                    "seed": seed,
                    "transitions": report["actual_transitions"],
                    "training_s": report["training_seconds"],
                    "evaluation_s": report["evaluation_seconds"],
                    "evaluation_steps": sum(
                        c["development"]["all"]["steps"] for c in report["curve"]
                    ),
                    "training_steps_per_s": report["transitions_per_second"],
                }
            )
        historic[algo] = observations
        rates[algo] = {
            "train_steps_per_s": sum(r["transitions"] for r in observations)
            / sum(r["training_s"] for r in observations),
            "eval_steps_per_s": sum(r["evaluation_steps"] for r in observations)
            / sum(r["evaluation_s"] for r in observations),
        }
    path = ROOT / "results/m3_failure_modes/demo_init_scientific/costs.csv"
    evidence[str(path.relative_to(ROOT))] = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()
    with path.open() as stream:
        cells = list(csv.DictReader(stream))
    trace_rate = sum(int(c["online_steps"]) for c in cells) / sum(
        float(c["online_s"]) for c in cells
    )
    return {
        "status": "proposed, unexecuted, separate release required",
        "source_sha256": evidence,
        "historical_m3": historic,
        "historical_rates": rates,
        "historical_instrumented_sac_online_steps_per_s": trace_rate,
        "projected_seconds_serial_training_from_m3": sum(
            4 * 409600 / r["train_steps_per_s"] for r in rates.values()
        ),
        "projected_seconds_serial_training_using_instrumented_sac_rate": 4
        * 409600
        / rates["ppo"]["train_steps_per_s"]
        + 4 * 409600 / trace_rate,
        "projected_seconds_eval_at_max_steps_from_m3": sum(
            4 * (5 * 100 + 2 * (200 + 100)) * 160 / r["eval_steps_per_s"]
            for r in rates.values()
        ),
        "candidate_ids_half_open": {
            "train": [2031000000, 2031100000],
            "diagnostic": [2031200000, 2031200100],
            "fresh_iid": [2031210000, 2031210200],
            "fresh_adaptive": [2031220000, 2031220100],
            "synthetic_only": [2031230000, 2031230016],
        },
        "pairs": [
            {
                "pair": i + 1,
                "init": 2031300001 + a,
                "resets": 2031300101 + b,
                "online": 2031300201 + i,
                "order": order,
            }
            for i, (a, b, order) in enumerate(
                (
                    (0, 0, ["ppo", "sac"]),
                    (1, 1, ["sac", "ppo"]),
                    (0, 1, ["sac", "ppo"]),
                    (1, 0, ["ppo", "sac"]),
                )
            )
        ],
        "bootstrap_seed": 2031300301,
        "budget": {
            "cells": 8,
            "training_steps_per_cell": 409600,
            "training_steps_total": 8 * 409600,
            "checkpoint_steps": [0, 102400, 204800, 307200, 409600],
            "diagnostic_encounters": 8 * 5 * 100,
            "fresh_iid_encounters": 8 * 2 * 200,
            "adaptive_encounters": 8 * 2 * 100,
            "max_evaluation_steps": 8 * (5 * 100 + 2 * (200 + 100)) * 160,
            "sac_updates_per_optimizer": 4 * (409600 - 512),
            "sac_shared_replay_draws": 4 * (409600 - 512) * 64,
            "ppo_max_adam_steps": 4 * (409600 // 2048) * 10 * (2048 // 256),
            "ppo_max_optimized_rows": 4 * 409600 * 10,
        },
    }


if __name__ == "__main__":
    print(json.dumps(calculate(), indent=2))
