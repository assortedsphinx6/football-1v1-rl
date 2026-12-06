"""Foreground auxiliary SAC worker. Verify-only is the default; release is external."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from importlib.metadata import version
import signal
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PRIOR = ROOT.parent / "football-1v1-rl-r2"
ART = ROOT / "artifacts/wave2-r2-auxiliary"
ARMS = ("ordinary", "auxiliary")
STEPS = (0, 10240, 25600, 51200, 102400)
PIN = "8b92ab7b4efd2e0abec0f353cd9fbce07a224f86"
sys.path[:0] = [str(HERE), str(PRIOR / "results/r2")]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def save(p, data):
    b = json.dumps(data, allow_nan=False, indent=2).encode() + b"\n"
    with p.open("xb") as f:
        f.write(b)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def inputs(seal):
    reg = read(HERE / "registration.json")
    require(sha(HERE / "registration.json") == seal, "registration seal")
    require(
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PRIOR, text=True
        ).strip()
        == PIN,
        "R2a checkout",
    )
    for name, h in reg["sources"].items():
        require(sha(HERE / name) == h, name)
    for name, h in reg["prior_files"].items():
        require(sha(PRIOR / name) == h, name)
    import experiment as prior

    runtime = read(PRIOR / "results/m3_failure_modes/gate_d1/runtime.json")
    require(sys.version_info[:3] == (3, 11, 4), "Python version")
    from importlib.util import find_spec

    for pkg, v in runtime["versions"].items():
        require(version(pkg) == v, pkg)
    for module, h in runtime["modules"].items():
        require(sha(Path(find_spec(module).origin)) == h, module)
    import numpy as np

    with np.load(prior.parent.DATA, allow_pickle=False) as d:
        demo = prior.parent.select_demos(d)
        require(
            demo[0].shape == (5194, 14) and demo[1].shape == (5194, 2), "prefit pool"
        )
    return reg, prior, demo


@contextmanager
def retention_monitor(prior, arm, demo, seed):
    """Use the first-wave cell lifecycle with an explicit alternate actor update."""
    from loss import Imitation

    base_attach, old_arms = prior.attach, prior.ARMS
    result = {}

    def attach(model, freeze):
        require(not freeze, "full native actor update schedule")
        aux = Imitation(model.actor, *demo, seed) if arm == "auxiliary" else None
        # Register base gradient instrumentation AFTER imitation so norms describe
        # the gradient that Adam actually uses.
        monitor = base_attach(model, False)
        native_report = monitor.report

        def report():
            stats = native_report()
            extra = aux.report() if aux is not None else dict(batches=0, row_draws=0)
            require(
                extra["batches"] == (model._n_updates if aux else 0),
                "auxiliary batch census",
            )
            return dict(**stats, auxiliary=extra)

        monitor.report = report
        result["model"] = model
        return monitor

    prior.attach, prior.ARMS = attach, ARMS
    try:
        yield result
    finally:
        prior.attach, prior.ARMS = base_attach, old_arms


def intervals(paired, seed, stratified):
    import numpy as np

    x = np.asarray(paired, dtype=float)
    require(x.ndim == 3 and x.shape[0] == 3 and x.shape[2] == 3, "panel")
    n = x.shape[1]
    rng = np.random.Generator(np.random.PCG64(seed))
    draws = (
        np.column_stack(
            [
                rng.choice(np.arange(k, n, 2), (20000, len(range(k, n, 2))))
                for k in (0, 1)
            ]
        )
        if stratified
        else rng.integers(n, size=(20000, n))
    )
    out = []
    for matrix in [*x, x.mean(axis=0)]:
        ci = np.percentile(100 * matrix[draws].mean(axis=1), [2.5, 97.5], axis=0)
        out.append(
            {
                metric: dict(
                    effect_pp=float(100 * matrix[:, j].mean()), ci95=ci[:, j].tolist()
                )
                for j, metric in enumerate(
                    ("interception", "prevention", "active_defense")
                )
            }
        )
    return out


def reconcile(raw, reg, prior):
    import numpy as np

    effects = {k: [] for k in ("fresh", "adaptive")}
    results = {}
    sums = dict(
        online_steps=0,
        eval_steps=0,
        eval_encounters=0,
        prefit_batches=0,
        prefit_draws=0,
        replay_draws=0,
        aux_batches=0,
        aux_draws=0,
        actor=0,
        critic=0,
        alpha=0,
    )
    for pair in reg["pairs"]:
        directory = raw / str(pair["seed"])
        for witness in ("initial", "prefit", "warmup", "initial_diagnostics"):
            require(
                read(directory / "ordinary" / (witness + ".json"))
                == read(directory / "auxiliary" / (witness + ".json")),
                witness,
            )
        reference = {}
        for arm in ARMS:
            cell = directory / arm
            require(
                read(cell / "final_hash.json")["sha256"] == sha(cell / "final.pt"),
                "terminal checkpoint",
            )
            ledger = {}
            for step in STEPS:
                ck = read(cell / f"checkpoint-{step}.json")
                mon = ck["monitor"]
                n = max(0, step - 512)
                require(
                    ck["actor_sha"] == sha(cell / f"actor-{step}.pt"),
                    "actor checkpoint",
                )
                require(
                    ck["updates"]
                    == mon["optimizer_steps"]
                    == dict.fromkeys(("actor", "critic", "alpha"), n),
                    "Adam",
                )
                require(
                    mon["auxiliary"]["row_draws"]
                    == (128 * n if arm == "auxiliary" else 0),
                    "extra row uses",
                )
                for bank in (
                    ("diagnostic", "fresh", "adaptive")
                    if step == STEPS[-1]
                    else ("diagnostic",)
                ):
                    rows = [
                        json.loads(line)
                        for line in (cell / f"{step}-{bank}.jsonl")
                        .read_bytes()
                        .splitlines()
                    ]
                    ledger[bank, step] = [row[:3] for row in rows]
                    prior.scores(ledger[bank, step], reg["banks"][bank])
                    sums["eval_steps"] += sum(row[1] for row in rows)
                    sums["eval_encounters"] += len(rows)
                    if bank in effects:
                        x = np.array(
                            [
                                [
                                    int(r[2] == "interception"),
                                    int(r[2] != "goal"),
                                    int(r[2] in ("interception", "save")),
                                ]
                                for r in rows
                            ]
                        )
                        if arm == "ordinary":
                            reference[bank] = x
                        else:
                            effects[bank].append(x - reference[bank])
            summary = prior.cell_report(ledger, reg["banks"])
            written = read(cell / "report.json")
            require(all(v == written[k] for k, v in summary.items()), "cell report")
            sup = written["supervision"]
            sums["prefit_batches"] += sup["updates"]
            sums["prefit_draws"] += sup["rows_drawn"]
            sums["online_steps"] += mon["replay_transitions"]
            sums["replay_draws"] += mon["replay_row_draws"]
            for k, v in mon["optimizer_steps"].items():
                sums[k] += v
            sums["aux_batches"] += mon["auxiliary"]["batches"]
            sums["aux_draws"] += mon["auxiliary"]["row_draws"]
            results[f"{pair['seed']}/{arm}"] = summary
    require(
        {k: sums[k] for k in reg["exact_totals"]} == reg["exact_totals"],
        "global census",
    )
    require(sums["eval_steps"] <= reg["max_eval_steps"], "evaluation ceiling")
    comparisons = {
        k: intervals(v, reg["bootstrap_seed"], k == "fresh") for k, v in effects.items()
    }
    fresh = comparisons["fresh"]
    screens = dict(
        mean_interception=bool(fresh[-1]["interception"]["effect_pp"] >= 5),
        positive_pairs=bool(
            sum(v["interception"]["effect_pp"] > 0 for v in fresh[:3]) >= 2
        ),
        prevention=bool(fresh[-1]["prevention"]["effect_pp"] >= -2),
    )
    return dict(
        cells=results,
        totals=sums,
        conditional_intervals=comparisons,
        screen=screens,
        passes=bool(all(screens.values())),
    )


def save_endpoint(model, folder):
    import torch

    path = folder / "final.pt"
    with path.open("xb") as f:
        torch.save(
            dict(
                policy=model.policy.state_dict(),
                actor_adam=model.actor.optimizer.state_dict(),
                critic_adam=model.critic.optimizer.state_dict(),
                alpha_adam=model.ent_coef_optimizer.state_dict(),
                log_alpha=model.log_ent_coef.detach(),
                online_steps=model.num_timesteps,
                native_updates=model._n_updates,
            ),
            f,
        )
    save(folder / "final_hash.json", dict(sha256=sha(path)))


def execute(reg, prior, demo, seal):
    import torch

    require(
        torch.get_num_threads() == torch.get_num_interop_threads() == 1,
        "R6 single-thread settings",
    )
    require(
        os.getpid() == os.getpgrp() and signal.getitimer(signal.ITIMER_REAL)[0] > 0,
        "R6 foreground deadline",
    )
    require(shutil.disk_usage(ROOT).free >= 2 * 2**30, "entry free space")
    ART.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    save(
        ART / "entry.json",
        dict(pid=os.getpid(), pgid=os.getpgrp(), seal=seal, time=time.time()),
    )
    try:
        for i, pair in enumerate(reg["pairs"]):
            d = ART / str(pair["seed"])
            d.mkdir()
            for arm in (ARMS if i % 2 == 0 else ARMS[::-1]):
                require(shutil.disk_usage(ROOT).free >= 2**30, "per-cell free space")
                with retention_monitor(prior, arm, demo, pair["aux"]) as handle:
                    prior.cell(
                        d / arm,
                        arm,
                        pair,
                        read(prior.parent.CONFIG),
                        reg["banks"],
                        demo,
                    )
                    model = handle["model"]
                    save_endpoint(model, d / arm)

        complete = reconcile(ART, reg, prior)
        complete.update(seal=seal, elapsed_s=time.monotonic() - start)
        save(ART / "complete.pending", complete)
        (ART / "complete.pending").rename(ART / "complete.json")
    except BaseException as err:
        save(
            ART / "stopped.json",
            dict(error=repr(err), elapsed_s=time.monotonic() - start),
        )
        raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seal", required=True)
    cli.add_argument(
        "--mode", choices=("verify", "readback", "execute"), default="verify"
    )
    args = cli.parse_args()
    reg, prior, demo = inputs(args.seal)
    if args.mode == "execute":
        execute(reg, prior, demo, args.seal)
    elif args.mode == "readback":
        print(json.dumps(reconcile(ART, reg, prior), allow_nan=False))
    else:
        print(
            json.dumps(
                dict(
                    authenticated=args.seal,
                    eligible_rows=len(demo[0]),
                    scientific_steps=0,
                )
            )
        )
