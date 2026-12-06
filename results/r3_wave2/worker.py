"""Single foreground R6 entry point. No direct scientific launch."""

from dataclasses import asdict
import hashlib
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
import psutil
from plan import ROOT, HERE, CFG, make, schedule
from actors import load
from analysis import analyze

OUT = ROOT / "artifacts/r3-wave2-strategy"


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def episode(env, sid, policy, debit):
    obs, info = env.reset(seed=sid, options={"scenario_id": sid})
    assert info["scenario_id"] == sid
    pre = hashlib.sha256()
    prefix = []
    for _ in range(160):
        s = env.state
        act = policy(obs)
        if not s.shot:
            for vec in (
                s.attacker,
                s.attacker_v,
                s.keeper,
                s.keeper_v,
                s.ball,
                s.ball_v,
            ):
                pre.update(np.asarray(vec, dtype="<f8").tobytes())
            pre.update(np.float64(s.time).tobytes())
            pre.update(obs.tobytes())
            pre.update(np.asarray(act, dtype="<f8").tobytes())
            prefix.append(pre.hexdigest())
        debit["steps"] += 1
        obs, reward, term, trunc, info = env.step(act)
        if term or trunc:
            assert reward == info["base_reward"]
            return dict(
                scenario=asdict(env.scenario),
                prefix=prefix,
                **env.terminal_record(info),
            )
    raise RuntimeError("Encounter exceeded horizon")


def guard():
    if (
        not __debug__
        or torch.get_num_threads() != 1
        or torch.get_num_interop_threads() != 1
    ):
        raise ValueError("Require assertion-enabled single-thread R6 worker")
    log = ROOT.parent / "coordination/wave2/scheduler/events"
    events = [json.loads(p.read_bytes()) for p in sorted(log.glob("*.json"))]
    acq = next(
        e
        for e in reversed(events)
        if e["kind"] == "acquire" and e["job"] == "r3-strategy"
    )
    ent = next(
        e
        for e in reversed(events)
        if e["kind"] == "enter" and e["claim"] == acq["claim"]
    )
    if (
        ent["worker"] != [os.getpid(), psutil.Process().create_time()]
        or acq["owner"][0] != os.getppid()
        or any(
            e["kind"] == "release" and e.get("claim") == acq["claim"] for e in events
        )
    ):
        raise ValueError("R6 live grant required")
    return acq


def main():
    grant = guard()
    start = time.monotonic()
    OUT.mkdir(exist_ok=False, parents=True)
    budget = dict(resets=0, completed=0, steps=0)
    try:
        policies, ids = load()
        before = ids()
        save(
            OUT / "entry.json",
            dict(
                source=grant["grant"]["commit"],
                claim=grant["claim"],
                weights=before,
                registration_sha256=grant["grant"]["reservation_sha256"],
            ),
        )
        with (
            (OUT / "attempts.jsonl").open("x", buffering=1) as attempts,
            torch.inference_mode(),
        ):
            for stage in CFG["studies"]:
                with (OUT / (stage + ".jsonl")).open("xb", buffering=0) as log:
                    for key in schedule(stage):
                        assert budget["resets"] < CFG["max_resets"]
                        attempts.write(
                            json.dumps([stage, *key, budget["steps"]]) + "\n"
                        )
                        budget["resets"] += 1
                        r = episode(make(stage, key), key[0], policies[key[1]], budget)
                        r.update(
                            keeper=key[1],
                            aim=key[2],
                            arm=key[3],
                            timing=key[4],
                            draw=key[5],
                        )
                        log.write(
                            (
                                json.dumps(r, separators=(",", ":"), allow_nan=False)
                                + "\n"
                            ).encode()
                        )
                        budget["completed"] += 1
        summary = analyze(OUT)
        assert before == ids() and budget["resets"] == budget["completed"] == 7680
        assert (
            budget["steps"]
            == sum(s["steps"] for s in summary.values())
            <= CFG["max_steps"]
        )
        save(OUT / "summary.json", summary)
        save(
            OUT / "complete.json",
            dict(
                **budget,
                weights_after=before,
                elapsed_worker=time.monotonic() - start,
                fits=0,
                retries=0,
                files={
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sorted(OUT.iterdir())
                },
            ),
        )
    except BaseException as exc:
        save(
            OUT / "stopped.json",
            dict(**budget, error=repr(exc), elapsed=time.monotonic() - start),
        )
        raise


if __name__ == "__main__":
    main()
