"""R5a single-use worker. See protocol and launch.py; datasets and fits are exclusive."""

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import shutil
import time
from unittest.mock import patch

import numpy as np
import torch

from football_rl import offline_collect_r5 as r5
from football_rl.env import FootballEnv, Scenario
from football_rl.offline_data import (
    ROOT,
    OUTCOMES,
    config,
    file_hash,
    require,
    write_json,
)
from football_rl.offline_learning import Learner, tensor_hash, bellman

RAW, RESULT = r5.RAW, r5.RESULT
SEEDS = [1990300000 + i for i in range(3)]
SIZES = (300, 1500)
METHODS = ("bc", "iql")


def recipe():
    return dict(config()["learning"], critic_seed_base=100)


def cells():
    return [
        (size, seed, method) for seed in SEEDS for size in SIZES for method in METHODS
    ]


def selected(size, plan):
    return [r for r in plan if size == 1500 or r[4]]


def dataset_stage():
    plan = r5.allow_list()
    full = r5.collect(r5.ALLOW, RAW / "collection")
    small = r5.subset(full, plan)
    freeze = {}
    for size, data in [(1500, full), (300, small)]:
        target = RAW / str(size)
        rows = selected(size, plan)
        freeze[str(size)] = r5.freeze(data, target, rows)
        r5.read(target, freeze[str(size)], rows)
        shutil.copyfile(target / "manifest.json", RAW / f"manifest-{size}.json")
    restored_full = r5.read(RAW / "1500", freeze["1500"], plan)
    restored_small = r5.read(RAW / "300", freeze["300"], selected(300, plan))
    require(
        all(
            np.array_equal(value, restored_small[key])
            for key, value in r5.subset(restored_full, plan).items()
        ),
        "frozen nested identity",
    )
    write_json(RAW / "frozen.json", freeze)


def load_data(size):
    seal = json.loads((RAW / "frozen.json").read_bytes())
    return r5.read(RAW / str(size), seal[str(size)], selected(size, r5.allow_list()))


def fit(size, seed, method, d, directory):
    start = time.perf_counter()
    directory.mkdir()
    c = recipe()
    model = Learner(method, seed, c)
    initial = tensor_hash(model.actor)
    t = {
        k: torch.tensor(d[k])
        for k in ("obs", "action", "next_obs", "reward", "terminated")
    }

    def batch(idx):
        return {k: v[idx] for k, v in t.items()}

    rows = np.flatnonzero(d["split"] == 0)
    rng = np.random.default_rng(seed + 200)
    drawn = hashlib.sha256()
    curves = []
    for step in range(c["updates"] + 1):
        if step:
            idx = rng.choice(rows, c["batch_size"], replace=True)
            drawn.update(idx.astype("<i8", copy=False).tobytes())
            model.update(batch(idx))
        if step % c["diagnostic_interval"] == 0:
            for s in (0, 1):
                for phase in (0, 1):
                    idx = np.flatnonzero((d["split"] == s) & (d["obs"][:, 12] == phase))
                    if not len(idx):
                        continue
                    b = batch(idx)
                    diag = model.diagnostics(b)
                    if method == "iql":
                        with torch.no_grad():
                            q = torch.minimum(
                                *model.q_pair(model.targets, b["obs"], b["action"])
                            )
                            target = bellman(
                                b["reward"],
                                b["terminated"],
                                model.value(b["next_obs"]).flatten(),
                                c["gamma"],
                            )
                            diag.update(
                                minq_td_rmse=float((q - target).square().mean().sqrt()),
                                minq_td_bias=float((q - target).mean()),
                                outside_reward_bounds=int((q.abs() > 1).sum()),
                            )
                    curves.append(dict(step=step, split=s, phase=phase, **diag))
    require(all(n == 5000 for n in model.counters().values()), "optimizer budget")
    ckpt = directory / "checkpoint.pt"
    with ckpt.open("xb") as f:
        torch.save(
            dict(
                state=model.state_dict(),
                optimizers={k: v.state_dict() for k, v in model.optimizers.items()},
            ),
            f,
        )
    restored = restore(ckpt, seed, method)
    require(tensor_hash(restored) == tensor_hash(model), "checkpoint parity")
    write_json(directory / "curves.json", curves)
    report = dict(
        size=size,
        seed=seed,
        method=method,
        row_sha256=drawn.hexdigest(),
        initial_actor=initial,
        checkpoint=file_hash(ckpt),
        model=tensor_hash(model),
        dataset_manifest=file_hash(RAW / str(size) / "manifest.json"),
        rows_per_update=128,
        updates=5000,
        adam=model.counters(),
        seconds=time.perf_counter() - start,
    )
    write_json(directory / "fit.json", report)
    return report


def restore(path, seed, method):
    model = Learner(method, seed, recipe())
    model.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True)["state"], strict=True
    )
    return model.eval()


def name(size, seed, method):
    return f"{size}-{seed}-{method}"


def fit_stage():
    reports = []
    blocked = Counter()

    def guard(key):
        def forbidden(*args, **kwargs):
            blocked[key] += 1
            raise RuntimeError("forbidden offline call " + key)

        return forbidden

    with ExitStack() as stack:
        for cls, attrs in [
            (FootballEnv, ("__init__", "reset", "step")),
            (Scenario, ("from_id",)),
        ]:
            for attr in attrs:
                key = cls.__name__ + "." + attr
                blocked[key] = 0
                stack.enter_context(patch.object(cls, attr, guard(key)))
        for size, seed, method in cells():
            d = load_data(size)
            report = fit(size, seed, method, d, RAW / name(size, seed, method))
            reports.append(report)
            if method == "iql":
                previous = reports[-2]
                for field in ("row_sha256", "initial_actor", "dataset_manifest"):
                    require(previous[field] == report[field], "paired " + field)
            print("fitted", size, seed, method, flush=True)
        for size in SIZES:
            load_data(size)
    require(sum(blocked.values()) == 0, "simulator call")
    write_json(RAW / "fits.json", dict(calls=blocked, fits=reports))


def assess():
    fits = json.loads((RAW / "fits.json").read_bytes())["fits"]
    require(len(fits) == 12, "fit count")
    envs = {
        o: FootballEnv(config=r5.pitch(), opponent=o)
        for o in ("direct", "dribbling", "adaptive")
    }
    with (
        (RAW / "evaluation.jsonl").open("x", buffering=1) as ledger,
        torch.inference_mode(),
    ):
        for spec, (size, seed, method) in zip(fits, cells(), strict=True):
            require(
                (spec["size"], spec["seed"], spec["method"]) == (size, seed, method),
                "fit order",
            )
            ckpt = RAW / name(size, seed, method) / "checkpoint.pt"
            require(file_hash(ckpt) == spec["checkpoint"], "checkpoint digest")
            m = restore(ckpt, seed, method)

            def policy(s):
                return m.actor(torch.from_numpy(s)).numpy()

            for bank in (r5.IID, r5.ADAPTIVE):
                for sid in bank:
                    opponent = (
                        "adaptive"
                        if bank is r5.ADAPTIVE
                        else r5.TRAIN_OPPONENTS[sid % 2]
                    )
                    head = [size, seed, method, sid, opponent]
                    print(json.dumps(head + ["begin"]), file=ledger)
                    for end in r5.episode(envs[opponent], sid, opponent, policy):
                        pass
                    print(
                        json.dumps(
                            head + ["end", end["step"] + 1, OUTCOMES[end["outcome"]]]
                        ),
                        file=ledger,
                    )
            require(tensor_hash(m) == spec["model"], "evaluation model changed")
    for env in envs.values():
        env.close()


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("stage", choices=("collect", "fit", "assess"))
    args.add_argument("--seal", required=True)
    a = args.parse_args()
    require(a.seal == file_hash(RAW / "launch.json"), "launch seal")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    {"collect": dataset_stage, "fit": fit_stage, "assess": assess}[a.stage]()
