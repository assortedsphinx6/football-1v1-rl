"""Render registered outcomes from closed, reconciled tables."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parent


def rows(file):
    with (ROOT / file).open() as f:
        return list(csv.DictReader(f))


def main():
    curves = rows("diagnostic_curves.csv")
    seeds = sorted({r["seed"] for r in curves})
    colors = {"control": "#225675", "demo": "#ac461a"}
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.titleweight": "bold",
        }
    )
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.7), sharex=True, sharey="row")
    for j, seed in enumerate(seeds):
        axs[0, j].set_title(f"Seed {seed}")
        for arm, color in colors.items():
            selected = [r for r in curves if r["seed"] == seed and r["arm"] == arm]
            x = [int(r["step"]) / 1000 for r in selected]
            for i, y in enumerate(("interception_pp", "prevention_pp")):
                axs[i, j].plot(
                    x,
                    [float(r[y]) for r in selected],
                    color=color,
                    marker="o",
                    ms=4,
                    lw=2.2,
                )
        for ax in axs[:, j]:
            ax.set_xticks([0, 25.6, 51.2, 102.4])
            ax.grid(axis="y", alpha=0.22)
            ax.set_ylim(-3, 103)
    axs[0, 0].set_ylabel("Pre-release interceptions (%)")
    axs[1, 0].set_ylabel("Unconditional prevention (%)")
    fig.suptitle(
        "What the actor starts with, and what online SAC retains",
        x=0.07,
        y=0.986,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    fig.text(
        0.07,
        0.925,
        "100 shared diagnostic starts per checkpoint. Step zero follows initialization and precedes any online interaction.",
    )
    fig.legend(
        [Line2D([], [], color=v, lw=3) for v in colors.values()],
        ["Native SAC control", "Demonstration-initialized SAC"],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.905),
        ncol=2,
        frameon=False,
    )
    fig.subplots_adjust(
        top=0.76, bottom=0.12, left=0.09, right=0.98, hspace=0.20, wspace=0.15
    )
    fig.supxlabel("Online training transitions (thousands)", y=0.035)
    fig.savefig(ROOT / "learning_curves.png", dpi=190)
    plt.close(fig)

    screen = rows("fresh_paired_effects.csv")
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.6))
    for ax, k, title, limit in zip(
        axs,
        ("interception", "prevention"),
        ("Pre-release interception", "Unconditional goal prevention"),
        (5, -2),
    ):
        ax.axvline(0, color="#a2abb0", lw=1)
        ax.axvline(limit, color="#a94c24", ls="--", lw=1.7)
        ordered = [screen[-1], *screen[:-1]]
        for i, r in enumerate(ordered):
            delta, lo, hi = [
                float(r[k + t]) for t in ("_delta_pp", "_low_pp", "_high_pp")
            ]
            ax.hlines(i, lo, hi, color="#225675", lw=2)
            ax.scatter(
                delta,
                i,
                color="#225675",
                s=43 if i == 0 else 27,
                marker="D" if i == 0 else "o",
                zorder=3,
            )
        ax.set(
            yticks=range(4),
            yticklabels=["Pooled", *seeds],
            ylim=(3.6, -0.6),
            xlabel="Demo minus control (percentage points)",
        )
        ax.tick_params(axis="y", length=0)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", color="#e3e8eb")
        ax.margins(x=0.10)
    fig.suptitle(
        "Terminal fresh performance at 102,400 online transitions",
        x=0.035,
        y=0.99,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    fig.text(
        0.035,
        0.89,
        "Intervals resample shared starts within opponent. Dashed lines mark the pooled thresholds.",
    )
    fig.subplots_adjust(left=0.13, right=0.97, top=0.72, bottom=0.16, wspace=0.43)
    fig.savefig(ROOT / "fresh_screen.png", dpi=190, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)

    ret = rows("retention.csv")
    fig, axs = plt.subplots(2, 3, figsize=(11, 6), sharey=True, sharex=True)
    for j, seed in enumerate(seeds):
        axs[0, j].set_title("Seed " + seed)
        for i, arm in enumerate(colors):
            ax = axs[i, j]
            data = [r for r in ret if r["seed"] == seed and r["arm"] == arm]
            times = np.arange(len(data))
            initial = np.array([int(r["retained"]) for r in data])
            other = np.array([int(r["new_vs_initial"]) for r in data])
            ax.bar(
                times,
                initial,
                color="#4b6993",
                width=0.66,
                label="Intercepted at step zero",
            )
            ax.bar(
                times,
                other,
                bottom=initial,
                color="#d68d4a",
                width=0.66,
                label="Other intercepted starts",
            )
            ax.set_xticks(times, ["0", "10.2", "25.6", "51.2", "102.4"])
            ax.grid(axis="y", alpha=0.20)
    axs[0, 0].set_ylabel("Control\nintercepted IDs")
    axs[1, 0].set_ylabel("Demo-initialized\nintercepted IDs")
    fig.suptitle(
        "Which diagnostic starts were still intercepted?",
        x=0.06,
        y=0.99,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=2,
        frameon=False,
    )
    fig.subplots_adjust(
        left=0.1, right=0.98, top=0.78, bottom=0.14, hspace=0.22, wspace=0.15
    )
    fig.supxlabel("Online training transitions (thousands)", y=0.045)
    fig.savefig(ROOT / "retention.png", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    main()
