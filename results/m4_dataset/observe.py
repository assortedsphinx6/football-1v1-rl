"""One-time observation of the official CLI. Invoking this script again is unauthorized."""

from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
from football_rl.env import FootballEnv

OUTPUT = Path("artifacts/m4-mixed-paired-v1/dataset-01")
RECEIPT = Path(__file__).with_name("witness.json")


def main():
    if OUTPUT.exists() or RECEIPT.exists():
        raise FileExistsError("A collection or its receipt already exists")
    hashes = {
        k: sha256()
        for k in (
            "obs",
            "action",
            "reward",
            "next_obs",
            "terminated",
            "truncated",
            "scenario_id",
            "outcome",
        )
    }
    original_reset, original_step = FootballEnv.reset, FootballEnv.step
    active = None
    resets = steps = 0

    def reset(env, *, options, **kwargs):
        nonlocal active, resets
        assert active is None and resets < 300 and env.bank == "train"
        assert 1_000_000 <= options["scenario_id"] < 901_000_000
        obs, info = original_reset(env, options=options, **kwargs)
        active = obs.copy()
        resets += 1
        return obs, info

    def step(env, action):
        nonlocal active, steps
        assert active is not None
        hashes["obs"].update(active.tobytes())
        hashes["action"].update(action.tobytes())
        obs, r, t, h, info = original_step(env, action)
        for k, v in (
            ("reward", np.float32(r)),
            ("next_obs", obs),
            ("terminated", np.bool_(t)),
            ("truncated", np.bool_(h)),
            ("scenario_id", np.int64(info["scenario_id"])),
        ):
            hashes[k].update(v.tobytes())
        hashes["outcome"].update((info["outcome"] + "\n").encode())
        active = None if t or h else obs.copy()
        steps += 1
        return obs, r, t, h, info

    sys.argv = [
        "football_rl.offline_collect",
        "official",
        "--authorize-official-collection",
        "--output",
        str(OUTPUT),
    ]
    start = perf_counter()
    try:
        with (
            patch.object(FootballEnv, "reset", reset),
            patch.object(FootballEnv, "step", step),
        ):
            runpy.run_module("football_rl.offline_collect", run_name="__main__")
    finally:
        with RECEIPT.open("x") as f:
            json.dump(
                dict(
                    cli_seconds=perf_counter() - start,
                    resets=resets,
                    steps=steps,
                    sha256={k: h.hexdigest() for k, h in hashes.items()},
                ),
                f,
                indent=2,
            )
            f.write("\n")


if __name__ == "__main__":
    main()
