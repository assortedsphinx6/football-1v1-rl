"""Generate paired scientific tables on completed fits only (read-only inputs)."""

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean

raw = Path("artifacts/r5b-v1")
res = Path("results/r5b")


def table(name, rows):
    with (res / name).open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    fs = json.loads((raw / "fitset.json").read_bytes())["fits"]
    results = json.loads((raw / "results.json").read_bytes())
    endpoints = []
    for r in results["endpoints"]:
        n = sum(r[k] for k in ("goal", "interception", "save", "miss", "truncated"))
        endpoints.append(
            dict(
                **r,
                prevention_pct=100
                * (r["interception"] + r["save"] + r["miss"])
                / (n - r["truncated"]),
                active_defense_pct=100 * (r["interception"] + r["save"]) / n,
            )
        )
    table("endpoints.csv", endpoints)
    table(
        "paired.csv",
        [
            dict(
                **{k: v for k, v in r.items() if k not in ("seed", "ci")},
                **{"pair_" + str(i): v for i, v in enumerate(r["seed"])},
                low=r["ci"][0],
                high=r["ci"][1],
            )
            for r in results["contrasts"]
        ],
    )
    curves = []
    for spec in fs:
        for d in json.loads((raw / spec["id"] / "diagnostics.json").read_bytes()):
            curves.append(
                {k: spec[k] for k in ["id", "arm", "method", "actor", "critic", "row"]}
                | {
                    k: d[k]
                    for k in ["step", "support", "phase", "rows", "nll", "action_rmse"]
                }
                | {
                    k: d.get(k)
                    for k in ["critic_loss", "value_loss", "ess", "cap_fraction"]
                }
            )
    table("validation.csv", curves)


if __name__ == "__main__":
    main()
