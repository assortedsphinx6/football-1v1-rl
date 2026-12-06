"""Publish authenticated closed R2a evidence. No model or simulator construction."""

import csv
import hashlib
import gzip
import json
from pathlib import Path
import shutil
import zipfile

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from readback import ROOT, STEPS, read, reconcile, sha

HERE = ROOT / "results/r2"
RAW = ROOT / "artifacts/r2a-retention-v1"
OUT = HERE / "empirical"


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build():
    reg = read(HERE / "registration.json")
    assert not (RAW / "success.json").exists() and not (RAW / "complete.json").exists()
    assert (RAW / "stopped.json").exists() and "not JSON serializable" in (
        RAW / "worker.log"
    ).read_text()
    assert read(RAW / "entry.json")["seal"] == sha(HERE / "registration.json")
    r = reconcile(RAW, reg)
    OUT.mkdir(exist_ok=True)
    # Preserve native stop and the partial writer output. Convert only scalar types
    # in the separately named offline result; scientific equations stay sealed.
    (OUT / "reconciled.json").write_text(
        json.dumps(r, default=lambda v: v.item(), allow_nan=False, indent=2) + "\n"
    )
    for name in (
        "entry.json",
        "identity.json",
        "stopped.json",
        "resources.jsonl",
        "worker.log",
    ):
        shutil.copyfile(RAW / name, OUT / name)
    (partial,) = RAW.glob(".complete.json.*.tmp")
    (OUT / "unpublished_receipt.partial.gz").write_bytes(
        gzip.compress(partial.read_bytes(), mtime=0)
    )
    for name in ("launch.json", "supervisor.log", "job.plist"):
        shutil.copyfile(RAW.with_name("r2a-launch-v1") / name, OUT / name)
    with zipfile.ZipFile(
        OUT / "native_cells.zip", "w", compression=zipfile.ZIP_DEFLATED
    ) as z:
        for name, digest in r["raw_files"].items():
            assert sha(RAW / name) == digest
            z.write(RAW / name, name)
    with zipfile.ZipFile(OUT / "native_cells.zip") as z:
        assert all(
            hashlib.sha256(z.read(name)).hexdigest() == digest
            for name, digest in r["raw_files"].items()
        )
    diagnostics = []
    terminal = []
    monitor = []
    effects = []
    exposures = []
    costs = []
    for c in r["cells"]:
        seed = c["seed"]
        arm = c["arm"]
        ident = dict(seed=seed, arm=arm)
        folder = RAW / str(seed) / arm
        for step, curve, ret in zip(STEPS, c["curve"], c["retention"]):
            diagnostics.append(
                dict(
                    **ident,
                    step=step,
                    **curve["counts"],
                    prevention_pct=curve["prevention"],
                    **ret,
                    **c["geometry"][f"{step}/diagnostic"],
                )
            )
            checkpoint = read(folder / f"checkpoint-{step}.json")
            m = checkpoint["monitor"]
            row = dict(
                **ident,
                step=step,
                temperature=checkpoint["alpha"],
                **m["optimizer_steps"],
                replay_draws=m["replay_row_draws"],
                discoveries=len(m["interception_exposures"]),
                interception_draws=sum(
                    e["samples"] for e in m["interception_exposures"]
                ),
            )
            for name, g in m["gradient_l2"].items():
                row[name + "_gradient_observations"] = g["count"]
                row[name + "_gradient_mean_l2"] = (
                    g["sum_l2"] / g["count"] if g["count"] else None
                )
                row[name + "_gradient_max_l2"] = g["max_l2"] if g["count"] else None
            monitor.append(row)
        exposures.extend(dict(**ident, **e) for e in m["interception_exposures"])
        costs.append(
            dict(
                **ident,
                first_training_interception=c["first_training_interception"],
                post_thaw_auc=c["post_thaw_retention_auc_pct"],
                online_seconds=c["online_seconds"],
                eval_seconds=c["eval_seconds"],
                fit_seconds=c["supervision"]["elapsed_s"],
                **c["training_outcomes"],
                terminal_interception_draws=c["replay_interception_draws"],
            )
        )
        for bank, v in c["terminal"].items():
            terminal.append(
                dict(
                    **ident,
                    bank=bank,
                    **v["counts"],
                    prevention_pct=v["prevention"],
                    steps=v["steps"],
                    **c["geometry"][f"102400/{bank}"],
                )
            )
    for bank, panels in r["contrasts"].items():
        for panel, d in zip(
            [str(p["seed"]) for p in reg["pairs"]] + ["equal_pair"], panels
        ):
            for metric, e in d.items():
                effects.append(
                    dict(
                        bank=bank,
                        panel=panel,
                        metric=metric,
                        delta_pp=e["effect_pp"],
                        low=e["ci95"][0],
                        high=e["ci95"][1],
                    )
                )
    write("diagnostics.csv", diagnostics)
    write("terminal.csv", terminal)
    write("optimizer_and_replay.csv", monitor)
    if exposures:
        write("interceptions.csv", exposures)
    # All supported labels occur in training_outcomes only when observed.
    for row in costs:
        for key in ("goal", "miss", "interception", "save"):
            row.setdefault(key, 0)
    write("training.csv", costs)
    write("effects.csv", effects)


if __name__ == "__main__":
    build()
