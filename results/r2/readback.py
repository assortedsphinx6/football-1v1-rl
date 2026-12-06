"""Closed-ledger scientific decision and accounting. Reads no reserved populations."""

import hashlib
import json
from collections import Counter
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "results/m3_failure_modes/demo_init_sac"))
from analysis import STEPS, cell_report, require


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def intervals(paired, seed, stratified):
    x = np.asarray(paired, dtype=float)
    require(x.shape == (3, 100, 2), "paired scenario census")
    rng = np.random.default_rng(seed)
    ids = (
        np.column_stack(
            [rng.choice(np.arange(k, 100, 2), (20000, 50)) for k in range(2)]
        )
        if stratified
        else rng.integers(100, size=(20000, 100))
    )
    rows = []
    for matrix in [*x, x.mean(axis=0)]:
        ci = np.percentile(matrix[ids].mean(axis=1) * 100, [2.5, 97.5], axis=0)
        rows.append(
            {
                k: dict(effect_pp=100 * matrix[:, j].mean(), ci95=ci[:, j].tolist())
                for j, k in enumerate(("interception", "prevention"))
            }
        )
    return rows


def reconcile(raw, reg):
    raw = Path(raw)
    total = Counter()
    cells = []
    bank_diffs = {"fresh": [], "adaptive": []}
    for pair in reg["pairs"]:
        seed = pair["seed"]
        pair_dir = raw / str(seed)
        for name in ("initial", "prefit", "warmup", "initial_diagnostics"):
            require(
                read(pair_dir / "ordinary" / (name + ".json"))
                == read(pair_dir / "freeze" / (name + ".json")),
                name,
            )
        reference = {}
        for arm in ("ordinary", "freeze"):
            folder = pair_dir / arm
            report = read(folder / "report.json")
            training = [
                json.loads(l)
                for l in (folder / "training.jsonl").read_bytes().splitlines()
            ]
            starts = [t for t, s, n, o in training if o == "interception"]
            require(
                (starts[0] if starts else None)
                == report["first_training_interception"],
                "online discovery",
            )
            require(
                dict(Counter(o for t, s, n, o in training))
                == report["training_outcomes"],
                "training outcomes",
            )
            require(
                all(
                    reg["banks"]["train"][0] <= s < reg["banks"]["train"][1]
                    and 1 <= n <= 160
                    for t, s, n, o in training
                ),
                "online population",
            )
            require(
                all(
                    t == last + n
                    for (t, s, n, o), last in zip(
                        training, [0] + [r[0] for r in training[:-1]]
                    )
                ),
                "training chronology",
            )
            ledgers = {}
            geometry = {}
            for step in STEPS:
                checkpoint = read(folder / f"checkpoint-{step}.json")
                require(
                    checkpoint["actor_sha"] == sha(folder / f"actor-{step}.pt"),
                    "snapshot identity",
                )
                for bank in (
                    ("diagnostic", "fresh", "adaptive")
                    if step == STEPS[-1]
                    else ("diagnostic",)
                ):
                    rows = [
                        json.loads(l)
                        for l in (folder / f"{step}-{bank}.jsonl")
                        .read_bytes()
                        .splitlines()
                    ]
                    ledgers[bank, step] = [r[:3] for r in rows]
                    duration, closing, wall = np.sum(
                        np.array([r[3:] for r in rows]), axis=0
                    )
                    geometry[f"{step}/{bank}"] = dict(
                        pre_s=float(duration),
                        closing_mps=float(closing / duration) if duration else None,
                        wall_fraction=float(wall / duration) if duration else None,
                    )
                    total["eval_encounters"] += len(rows)
                    total["eval_steps"] += sum(r[1] for r in rows)
            recomputed = cell_report(ledgers, reg["banks"])
            require(
                all(report[k] == v for k, v in recomputed.items()), "native cell report"
            )
            for bank in bank_diffs:
                matrix = np.array(
                    [
                        [int(o == "interception"), int(o != "goal")]
                        for _, _, o in ledgers[bank, STEPS[-1]]
                    ]
                )
                if arm == "ordinary":
                    reference[bank] = matrix
                else:
                    bank_diffs[bank].append(matrix - reference[bank])
            m = checkpoint["monitor"]
            require(
                checkpoint["updates"] == m["optimizer_steps"] == report["updates"],
                "optimizer accounting",
            )
            require(
                [e["transition"] for e in m["interception_exposures"]] == starts,
                "replay discoveries",
            )
            fractions = [r["fraction"] for r in report["retention"]]
            # Both checkpoints are strictly after thaw, avoiding guaranteed retention at 10240.
            auc = (
                None
                if fractions[0] is None
                else 100 * (fractions[2] + fractions[3]) / 2
            )
            cells.append(
                dict(
                    seed=seed,
                    arm=arm,
                    post_thaw_retention_auc_pct=auc,
                    geometry=geometry,
                    replay_interception_draws=sum(
                        r["samples"] for r in m["interception_exposures"]
                    ),
                    replay_interceptions_ever_sampled=sum(
                        r["samples"] > 0 for r in m["interception_exposures"]
                    ),
                    **report,
                )
            )
            total.update(report["updates"])
            total.update(
                training_steps=m["replay_transitions"],
                replay_row_draws=m["replay_row_draws"],
                supervised_updates=report["supervision"]["updates"],
                supervised_draws=report["supervision"]["rows_drawn"],
            )
    require(
        total["training_steps"] == 614400
        and total["critic"] == total["alpha"] == 611328
        and total["actor"] == 582144,
        "native budget",
    )
    require(
        total["eval_encounters"] == 4200
        and total["eval_steps"] <= 672000
        and total["supervised_updates"] == 12000
        and total["supervised_draws"] == 1536000
        and total["replay_row_draws"] == 39124992,
        "allocation totals",
    )
    effects = {
        b: intervals(x, reg["bootstrap_seed"], b == "fresh")
        for b, x in bank_diffs.items()
    }
    f = effects["fresh"]
    tests = dict(
        mean_interception=f[-1]["interception"]["effect_pp"] >= 5,
        positive_pairs=sum(p["interception"]["effect_pp"] > 0 for p in f[:3]) >= 2,
        prevention=f[-1]["prevention"]["effect_pp"] >= -2,
    )
    return dict(
        totals=dict(total),
        cells=cells,
        contrasts=effects,
        criteria=tests,
        pass_screen=all(tests.values()),
        raw_files={
            str(p.relative_to(raw)): sha(p)
            for pair in reg["pairs"]
            for p in sorted((raw / str(pair["seed"])).rglob("*"))
            if p.is_file()
        },
    )
