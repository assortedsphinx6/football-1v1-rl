"""Immutable, outcome-independent wave-two schedule and policy source."""

from itertools import product
import json
from pathlib import Path
from football_rl.research.strategic import Strategy, StrategicEnv

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "configs/r3_wave2.json").read_bytes())
ALLOW = json.loads((HERE / "allowlist.json").read_bytes())


def schedule(stage):
    spec = CFG["studies"][stage]
    return product(
        ALLOW[stage],
        spec["keepers"],
        spec["aims"],
        spec["steering"],
        spec["timings"],
        range(spec["draws"]),
    )


def make(stage, key, fixture=False):
    sid, k, aim, arm, timing, draw = key
    if fixture:
        limits = CFG["physical_ids"]["mechanical_fixture"]
        if sid not in range(*limits):
            raise ValueError("Use an allocated mechanical witness")
    else:
        if sid not in ALLOW[stage]:
            raise ValueError("ID outside assessment allow-list")
        spec = CFG["studies"][stage]
        if not (
            k in spec["keepers"]
            and aim in spec["aims"]
            and arm in spec["steering"]
            and timing in spec["timings"]
            and 0 <= draw < spec["draws"]
        ):
            raise ValueError("Unregistered assignment")
        limits = CFG["physical_ids"][
            "actual_candidates" if stage == "geometry" else stage
        ]
    return StrategicEnv(
        Strategy(aim, timing, arm, 4 if stage == "risk" else 0),
        range(*limits),
        draw,
        CFG["rng_domains"]["nested_noise"][0],
    )
