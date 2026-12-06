"""One fixed fit with independently hashed sampler trajectories and isolation guards."""

from contextlib import ExitStack
import hashlib
import time
from unittest.mock import patch
import numpy as np
import torch
from football_rl.env import FootballEnv, Scenario
from core import *


def fit(spec, d):
    start = time.perf_counter()
    arm, method = spec["arm"], spec["method"]
    target = OUT / spec["id"]
    target.mkdir(exist_ok=False)
    isolated = method == "iql" and arm in ("phase", "episode")
    actor_sampler = Sampler(d, arm)
    native_sampler = Sampler(d, "native") if isolated else actor_sampler
    rng = np.random.default_rng(
        spec["extra"] if method == "bc" and arm in ("phase", "episode") else spec["row"]
    )
    extra = np.random.default_rng(spec["extra"])
    h1, h2 = hashlib.sha256(), hashlib.sha256()
    tensors = {
        k: torch.from_numpy(d[k].copy())
        for k in ("obs", "action", "next_obs", "terminated", "reward")
    }

    def batch(idx):
        return {k: t[idx] for k, t in tensors.items()}

    m = model_for(spec)
    init = ol.tensor_hash(m.actor)
    critics = ol.tensor_hash(m.critics) if method == "iql" else None
    diag = []
    for step in range(5001):
        if step:
            n = native_sampler.draw(rng)
            a = actor_sampler.draw(extra) if isolated else n
            h1.update(n.astype("<i8", copy=False).tobytes())
            h2.update(a.astype("<i8", copy=False).tobytes())
            if isolated:
                actor_only_update(m, batch(n), batch(a))
            else:
                m.update(batch(n))
        if step in (0, 1000, 2500, 5000):
            # Full, identical validation support for all arms, plus common competent support.
            for pop in ("native", "competent"):
                val = rows_for(d, pop, 1)
                for phase in (0, 1):
                    idx = val[d["obs"][val, 12] == phase]
                    diag.append(
                        dict(
                            step=step,
                            support=pop,
                            phase=phase,
                            **m.diagnostics(batch(idx)),
                        )
                    )
    require(set(m.counters().values()) == {5000}, "native optimizer counts")
    path = target / "checkpoint.pt"
    with path.open("xb") as f:
        torch.save(
            dict(
                state=m.state_dict(),
                optimizers={k: v.state_dict() for k, v in m.optimizers.items()},
            ),
            f,
        )
    report = dict(
        **spec,
        initial_actor=init,
        initial_critics=critics,
        final_critics=ol.tensor_hash(m.critics) if method == "iql" else None,
        final_value=ol.tensor_hash(m.value) if method == "iql" else None,
        sha=file_hash(path),
        model=ol.tensor_hash(m),
        counters=m.counters(),
        native_rows=640000,
        extra_rows=640000 if isolated else 0,
        native_hash=h1.hexdigest(),
        actor_hash=h2.hexdigest(),
        elapsed=time.perf_counter() - start,
    )
    write_json(target / "diagnostics.json", diag)
    write_json(target / "fit.json", report)
    return report


def check_controls(reports):
    lookup = {r["id"]: r for r in reports}
    for r in reports:
        if r["arm"] in ("phase", "episode"):
            c = lookup[f"native-{r['i']}-{r['j']}-{r['method']}"]
            require(
                r["actor"] == c["actor"]
                and r["row"] == c["row"]
                and r["initial_actor"] == c["initial_actor"],
                "shared control",
            )
            if r["method"] == "iql":
                require(
                    all(
                        r[k] == c[k]
                        for k in (
                            "native_hash",
                            "initial_critics",
                            "final_critics",
                            "final_value",
                        )
                    ),
                    "critic distribution drift",
                )
        if r["method"] == "iql":
            b = lookup[r["id"].removesuffix("iql") + "bc"]
            require(r["initial_actor"] == b["initial_actor"], "method pairing")
            require(r["actor_hash"] == b["actor_hash"], "method sampler pairing")
