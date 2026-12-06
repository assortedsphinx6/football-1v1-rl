"""Render registered validation diagnostics and per-fit outcome rates from saved evidence."""

import csv
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path.cwd()
RAW = ROOT / "artifacts/r5a-v1"
OUT = ROOT / "results/r5a"


def read(p):
    return json.loads(p.read_bytes())


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    summary = read(RAW / "summary.json")
    rows = []
    for rec in summary["counts"]:
        c = rec["counts"]
        total = sum(c.values())
        resolved = total - c.get("truncated", 0)
        rows.append(
            {k: v for k, v in rec.items() if k != "counts"}
            | dict(
                episodes=total,
                resolved=resolved,
                **{
                    k: c.get(k, 0)
                    for k in ("goal", "interception", "save", "miss", "truncated")
                },
                prevention_pct=100 * (resolved - c.get("goal", 0)) / resolved,
            )
        )
    write("endpoints.csv", rows)
    curves = []
    for fit in read(RAW / "fits.json")["fits"]:
        p = RAW / f"{fit['size']}-{fit['seed']}-{fit['method']}" / "curves.json"
        for r in read(p):
            curves.append(
                {k: fit[k] for k in ("size", "method", "seed")}
                | {
                    k: r[k]
                    for k in ("step", "split", "phase", "rows", "action_rmse", "nll")
                }
                | {
                    k: r.get(k)
                    for k in ("minq_td_rmse", "minq_td_bias", "outside_reward_bounds")
                }
            )
    write("curves.csv", curves)
    fig, axes = plt.subplots(
        2, 2, figsize=(8.5, 5.8), sharex=True, sharey="row", layout="constrained"
    )
    xs = np.arange(0, 5001, 500)
    for phase in (0, 1):
        axes[0, phase].set_title(["Possession", "Flight"][phase])
        for size, color in [(300, "#a34028"), (1500, "#006d72")]:
            for method, style in [("bc", "--"), ("iql", "-")]:
                for row, metric in enumerate(["action_rmse", "minq_td_rmse"]):
                    if row and method == "bc":
                        continue
                    panel = [
                        r
                        for r in curves
                        if r["size"] == size
                        and r["method"] == method
                        and r["phase"] == phase
                        and r["split"] == 1
                    ]
                    y = np.array(
                        [[r[metric] for r in panel if r["step"] == x] for x in xs]
                    )
                    axes[row, phase].plot(
                        xs,
                        y.mean(1),
                        ls=style,
                        color=color,
                        label=f"{method.upper()} · {size}",
                    )
                    axes[row, phase].fill_between(
                        xs, y.min(1), y.max(1), color=color, alpha=0.075
                    )
        axes[1, phase].set_xlabel("Minibatch updates")
    axes[0, 0].set_ylabel("Submitted-action RMSE")
    axes[1, 0].set_ylabel("IQL Bellman RMSE")
    axes[0, 0].legend(frameon=False, ncol=2, fontsize=8)
    fig.suptitle("Frozen validation starts · mean and range across three fits")
    fig.savefig(OUT / "validation-curves.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
