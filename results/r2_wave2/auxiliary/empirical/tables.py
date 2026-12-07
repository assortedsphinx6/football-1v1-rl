"""Tabulate the independently reconciled observations, training exposure and effects."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = [2102540001, 2102540002, 2102540003]


def fmt(x, precision=2):
    return "—" if x is None else f"{x:.{precision}f}"


def table(lines, title, columns, rows):
    lines.extend(
        [
            "## " + title,
            "",
            "| " + " | ".join(columns) + " |",
            "|" + "---|" * len(columns),
        ]
    )
    lines.extend("| " + " | ".join(map(str, r)) + " |" for r in rows)
    lines.append("")


def build(data):
    cells = data["cells"]
    lines = [
        "# Auxiliary SAC numerical results",
        "",
        "All six policies used identical prefit doses. Rates use the assigned starts as denominator. "
        "The five diagnostic snapshots use 64 common starts. The terminal fresh IID and adaptive banks contain 200 and 100 starts per cell.",
        "",
    ]
    terminal = []
    diagnostics = []
    exposure = []
    training = []
    grads = []
    for c in cells:
        prefix = [c["seed"], c["arm"]]
        for r in c["assessments"]:
            if r["bank"] == "diagnostic":
                diagnostics.append(
                    [
                        *prefix,
                        r["step"],
                        r["counts"]["interception"],
                        r["counts"]["save"],
                        r["counts"]["miss"],
                        r["counts"]["goal"],
                        r["retained"],
                        r["lost"],
                        r["outside_initial"],
                        r["retained_after_intermediate_loss"],
                        fmt(r["closing_m_s"]),
                        fmt(r["wall_fraction"], 3),
                    ]
                )
            else:
                terminal.append(
                    [
                        *prefix,
                        r["bank"],
                        r["encounters"],
                        *[
                            r["counts"][k]
                            for k in ("interception", "save", "miss", "goal")
                        ],
                        *[
                            fmt(r["rates_pct"][k])
                            for k in ("interception", "prevention", "active_defense")
                        ],
                        fmt(r["closing_m_s"]),
                        fmt(r["wall_fraction"], 3),
                    ]
                )
        for cp in c["checkpoints"]:
            a = cp["auxiliary"]
            exposure.append(
                [
                    *prefix,
                    cp["step"],
                    cp["native"]["adam"]["actor"],
                    cp["native"]["replay_draws"],
                    a["batches"],
                    a["row_draws"],
                    fmt(a.get("mean_mse"), 5),
                    cp["interceptions"],
                    cp["sampled_terminals"],
                    cp["sampled_occurrences"],
                    fmt(cp["temperature"], 6),
                ]
            )
            grad = cp["grad_l2"]
            grads.append(
                [
                    *prefix,
                    cp["step"],
                    grad["actor"]["count"],
                    *[
                        (
                            fmt(grad[k]["sum_l2"] / grad[k]["count"], 5)
                            if grad[k]["count"]
                            else "—"
                        )
                        for k in ("actor", "critic", "alpha")
                    ],
                    fmt(grad["actor"]["max_l2"], 5) if grad["actor"]["count"] else "—",
                ]
            )
        tr = c["training_ledger"]
        outcomes = tr["wholly_stochastic_online"]
        total = sum(outcomes.values())
        training.append(
            [
                *prefix,
                tr["episodes"],
                tr["unfinished_steps"],
                tr["first_interception"] or "censored",
                total,
                *[outcomes.get(k, 0) for k in ("interception", "save", "miss", "goal")],
                fmt(100 * outcomes.get("interception", 0) / total),
                fmt(100 * (1 - outcomes.get("goal", 0) / total)),
                fmt(c["supervision"]["elapsed_s"]),
                fmt(c["online_s"]),
                fmt(c["eval_s"]),
            ]
        )
    table(
        lines,
        "Deterministic terminal outcomes",
        [
            "Seed",
            "Arm",
            "Bank",
            "Assigned",
            "Intercepted",
            "Saved",
            "Missed",
            "Goals",
            "Intercept %",
            "Prevent %",
            "Active defense %",
            "Closing m/s",
            "Wall fraction",
        ],
        terminal,
    )
    effects = []
    for bank in ("fresh", "adaptive"):
        for seed, d in zip([*SEEDS, "Equal pair"], data["effects"][bank]):
            effects.append(
                [
                    bank,
                    seed,
                    *[
                        f"{d[k]['effect_pp']:+.2f} [{fmt(d[k]['ci95'][0])}, {fmt(d[k]['ci95'][1])}]"
                        for k in ("interception", "prevention", "active_defense")
                    ],
                ]
            )
    table(
        lines,
        "Auxiliary minus ordinary, percentage points with conditional 95% intervals",
        ["Bank", "Seed", "Interception", "Prevention", "Active defense"],
        effects,
    )
    lines.extend(
        [
            "Twenty thousand bootstrap draws keep the six policies together for each physical start. Fresh IID resampling preserves opponent strata. Adaptive resampling uses the common adaptive IDs. The three pairs are fixed.",
            "",
        ]
    )
    table(
        lines,
        "Deterministic diagnostics and retention",
        [
            "Seed",
            "Arm",
            "Online step",
            "Intercepted",
            "Saved",
            "Missed",
            "Goals",
            "Retained from zero",
            "Lost from zero",
            "Outside initial",
            "Retained after an observed loss",
            "Closing m/s",
            "Wall fraction",
        ],
        diagnostics,
    )
    table(
        lines,
        "Stochastic online training outcomes and timing",
        [
            "Seed",
            "Arm",
            "Completed episodes incl. warm-up",
            "Unfinished steps",
            "First training interception step",
            "Entirely post-warmup episodes",
            "Intercepted",
            "Saved",
            "Missed",
            "Goals",
            "Intercept %",
            "Prevent %",
            "Prefit s",
            "Online s",
            "Eval and snapshot s",
        ],
        training,
    )
    lines.extend(
        [
            "Every episode in the four-column outcome decomposition began after the 512 uniform warm-up transitions. "
            "The native stochastic policy and its replay changed during collection. The first-discovery step covers all training, including warm-up. "
            "Warm-up and split-boundary decompositions are retained in readback.json. This study did not allocate stochastic deployment on the terminal banks.",
            "",
        ]
    )
    table(
        lines,
        "Optimizer and cumulative data exposure",
        [
            "Seed",
            "Arm",
            "Step",
            "Updates per native optimizer",
            "Replay rows",
            "Auxiliary batches",
            "Auxiliary rows",
            "Cumulative unweighted MSE",
            "Contact terminals",
            "Distinct sampled",
            "Terminal-row draws",
            "Temperature",
        ],
        exposure,
    )
    table(
        lines,
        "Sampled gradient norms",
        [
            "Seed",
            "Arm",
            "Step",
            "Samples per optimizer",
            "Mean actor L2",
            "Mean critic L2",
            "Mean temperature L2",
            "Maximum actor L2",
        ],
        grads,
    )
    lines.extend(
        [
            "Gradients were measured every 128 native updates. Adam received the summed gradient of both treated actor losses. The monitor measured its norm. "
            "The cumulative auxiliary draw identity and MSE at each checkpoint are retained. Separate auxiliary-only gradient norms and angles were not recorded.",
            "",
        ]
    )
    table(
        lines,
        "Terminal model custody",
        ["Seed", "Arm", "Actor snapshot SHA-256", "Native endpoint SHA-256"],
        (
            [
                c["seed"],
                c["arm"],
                c["checkpoints"][-1]["actor_sha256"],
                c["final_sha256"],
            ]
            for c in cells
        ),
    )
    return "\n".join(lines)


if __name__ == "__main__":
    print(build(json.loads((HERE / "readback.json").read_bytes())).rstrip())
