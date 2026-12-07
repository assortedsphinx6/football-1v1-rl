"""Foreground numerical worker. The terminal supervisor supplies a live R6 claim via stdin."""

import json
import os
from pathlib import Path
import re
import sqlite3
from contextlib import closing
import sys
import time
from types import SimpleNamespace

from .final_contract import Artifact, Fit
from .final_join import counted_factory
from .lifecycle import Execution, write_new
from .protocol import canonical, digest, safe_path
from results.final_readiness.claims import enter_worker, leave_worker, require
from results.final_readiness.resources import read, schedule_check


def fit_from(spec):
    return Fit(
        **{k: Artifact(**v) if isinstance(v, dict) else v for k, v in spec.items()}
    )


def run_cell(name, cell, reg, grant, root, folder):
    from .final_env import make_env

    require(
        re.fullmatch(r"[A-Za-z0-9_.-]+", name) is not None and name not in (".", ".."),
        "invalid cell name",
    )
    inputs = {s["path"]: s["sha256"] for s in cell["inputs"].values()}
    for spec in cell["inputs"].values():
        Artifact(**spec).verified_path(root)
    folder.mkdir()
    limits = cell["limits"]
    run = Execution(
        SimpleNamespace(
            spec=dict(
                kind="study",
                scope=reg["scope"],
                inputs=inputs,
                source_commit=reg["source_commit"],
                cells={name: cell},
                limits=limits,
                wall_seconds=max(0, grant["end_unix"] - time.time()),
                min_free_bytes=8 * 2**30,
            )
        ),
        folder,
    )
    run.final_context = {
        k: grant[k]
        for k in (
            "registration_sha256",
            "release_sha256",
            "runtime_sha256",
            "host_id",
            "claim_id",
        )
    }
    phase = cell["stage"]
    factory = None
    if phase != "offline":
        assignments = schedule_check(
            cell["schedule"], cell["version"], phase, cell["domains"]
        )
        factory = counted_factory(
            run,
            name,
            factory=make_env,
            version=cell["version"],
            assignments=assignments,
            latent_hashes=(r["latent_sha256"] for r in cell["schedule"]),
            phase={
                "training": "train",
                "assessment": "assessment",
                "collection": "collection",
                "diagnostic": "diagnostic",
            }[phase],
        )
    if phase == "training":
        from .final_online import fit_online

        actor = fit_online(
            fit_from(cell["fit"]), factory=factory, run=run, output_root=str(root)
        )
        receipt = actor.verified_path(root).parent / "receipt.json"
    elif phase == "offline":
        from .final_offline import fit_offline, fit_pilot

        fit = fit_pilot if reg["scope"] == "f1-pilot" else fit_offline
        actor = fit(fit_from(cell["fit"]), factory=None, run=run, output_root=str(root))
        receipt = actor.verified_path(root).parent / "receipt.json"
    elif phase == "collection":
        from .final_data import collect

        result = collect(
            Artifact(**cell["inputs"]["plan"]),
            factory=factory,
            run=run,
            output_root=str(root),
        )
        receipt = result.verified_path(root).parent / "receipt.json"
    else:
        from .final_evaluate import evaluate_cell

        result = evaluate_cell(name, cell, factory=factory, run=run, root=root)
        receipt = result.verified_path(root)
    require(
        receipt == safe_path(root, cell["receipt_path"]),
        "native receipt outside registered output",
    )
    require(
        json.loads(receipt.read_bytes())["status"] == "completed",
        "native cell incomplete",
    )


def main():
    import torch
    from .final_terminal import source_check

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    payload = json.load(sys.stdin)
    root = Path(payload["root"]).resolve(strict=True)
    grant = payload["grant"]
    uri = Path(payload["database"]).resolve(strict=True).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as con:
        require(
            con.execute("select value from identity").fetchall()
            == [(grant["registry_id"],)],
            "registry identity mismatch",
        )
        row = con.execute(
            "select c.grant_sha from claims c join live l on c.claim_id=l.claim_id where c.allocation=? and l.host=?",
            (grant["allocation"], grant["host_id"]),
        ).fetchone()
    require(row == (digest(canonical(grant)),), "worker requires a live R6 grant")
    ref = Artifact(**payload["registration"])
    reg = read(ref, root)
    require(
        ref.sha256 == grant["registration_sha256"]
        and reg["scope"] == grant["scope"]
        and reg["scope"] in ("f1-pilot", "f1-production")
        and reg["allocation"] == grant["allocation"]
        and reg["host_id"] == grant["host_id"]
        and reg["runtime_sha256"] == grant["runtime_sha256"]
        and reg["custody_root"] == str(root),
        "worker registration mismatch",
    )
    source_check(reg)
    host_root = Path(grant["host_root"])
    claim = enter_worker(host_root, grant, host_id=reg["host_id"], grant_sha256=row[0])
    try:
        job = safe_path(root, "work/" + reg["allocation"])
        for name in reg["order"]:
            cell = reg["cells"][name]
            marker = job / (name + ".entry.json")
            write_new(marker, dict(cell=name, pid=os.getpid(), unix=time.time()))
            print("Starting", name, flush=True)
            run_cell(name, cell, reg, grant, root, job / name)
            print("Completed", name, flush=True)
    finally:
        leave_worker(host_root, claim)


if __name__ == "__main__":
    main()
