"""Recompute published 95% intervals from saved whole-start outcomes on one CPU thread."""

from collections import defaultdict
from itertools import combinations
import subprocess
import json
import os
import sys

import schedule as q

for name in q.THREADS:
    os.environ[name] = "1"
import numpy as np
from panel_readback import pinned, readlines


def check(samples, bounds):
    computed = np.percentile(samples, [2.5, 97.5])
    np.testing.assert_allclose(computed, bounds, atol=1e-10, rtol=0)


def weights(rng, groups, n, draws, multinomial=False):
    # Count multiplicities of physical IDs once. Every policy uses the same draws.
    matrix = np.zeros((draws, n))
    for group in groups:
        g = np.array(group)
        if multinomial:
            matrix[:, g] = rng.multinomial(len(g), np.ones(len(g)) / len(g), size=draws)
        else:
            picked = rng.choice(g, (draws, len(g)))
            for idx, row in enumerate(picked):
                matrix[idx] += np.bincount(row, minlength=n)
    return matrix


def offline(root, r):
    base = (root / r["receipt_path"]).parent
    fits = q.read(base / "fitset.json")["fits"]
    published = q.read(base / "results.json")["contrasts"]
    ledger = defaultdict(dict)
    with (base / "assessment.jsonl").open() as f:
        for begin in f:
            cell, sid = json.loads(begin)
            ledger[cell][sid] = json.loads(next(f))["outcome"]
    rng = np.random.default_rng(r["rng_domains"]["bootstrap"][0])
    hits = {
        "interception": ["interception"],
        "save": ["save"],
        "active": ["save", "interception"],
        "prevention": ["save", "miss", "interception"],
    }
    for bank in ("iid", "adaptive"):
        ids = list(range(*r["physical_ids"][bank]))
        n = len(ids)
        groups = [range(j, n, 2) for j in (0, 1)] if bank == "iid" else [range(n)]
        w = weights(rng, groups, n, 10000)
        obs = np.array([[ledger[f["id"]][sid] for f in fits] for sid in ids])
        for metric, pos in hits.items():
            num = w @ np.isin(obs, pos).astype(float)
            den = (
                w @ (obs != "truncated").astype(float) if metric == "prevention" else n
            )
            by_cell = dict(
                zip((f["id"] for f in fits), (100 * num / den).T, strict=True)
            )
            for row in published:
                if (row["metric"], row["bank"]) != (metric, bank):
                    continue
                tr = row["arm"]
                ctl = "mixed" if tr == "competent" else "native"
                diffs = {
                    m: np.mean(
                        [
                            by_cell[f"{tr}-{i}-{i}-{m}"] - by_cell[f"{ctl}-{i}-{i}-{m}"]
                            for i in range(3)
                        ],
                        axis=0,
                    )
                    for m in ("bc", "iql")
                }
                d = (
                    diffs["iql"] - diffs["bc"]
                    if row["method"] == "interaction"
                    else diffs[row["method"]]
                )
                check(d, row["ci"])
    return len(published)


def prefit(root, r):
    base = (root / r["receipt_path"]).parent
    outcomes = defaultdict(list)
    for row in readlines(base / "raw/episodes.jsonl"):
        outcomes[str(row["seed"]), row["mode"], row["sid"]].append(row["interception"])
    ids = list(range(*r["physical_ids"]["balanced"]))
    seeds = list(pinned(r, "config")["actors"])
    w = (
        weights(
            np.random.default_rng(r["rng_domains"]["bootstrap"][0]),
            [range(j, 64, 2) for j in (0, 1)],
            64,
            20000,
            True,
        )
        / 64
    )
    published = q.read(base / "effects.json")["all_starts"]["contrasts"]
    n = 0
    for name, other in (("native", "mean"), ("half", "native"), ("half", "mean")):
        d = np.array(
            [
                [
                    100
                    * (
                        np.mean(outcomes[s, name, sid])
                        - np.mean(outcomes[s, other, sid])
                    )
                    for s in seeds
                ]
                for sid in ids
            ]
        )
        cols = w @ d
        for s, x in zip(seeds + ["equal_actor"], [*cols.T, cols.mean(1)], strict=True):
            check(x, published[s][name + "_minus_" + other]["interception"]["ci95"])
            n += 1
    return n


def ppo(root, r):
    raw = (root / r["receipt_path"]).parent / "raw"
    cfg = pinned(r, "config")
    stats = q.read(raw / "complete.json")["effects"]
    count = 0
    for bank in ("fresh", "adaptive"):
        n = cfg["banks"][bank][1] - cfg["banks"][bank][0]
        groups = [range(j, n, 2) for j in (0, 1)] if bank == "fresh" else [range(n)]
        w = (
            weights(
                np.random.default_rng(cfg["bootstrap_seed"] + int(bank == "adaptive")),
                groups,
                n,
                20000,
                True,
            )
            / n
        )
        diffs = []
        for p in cfg["pairs"]:
            indicators = []
            for arm in ("control", "demo"):
                y = [
                    x[2]
                    for x in readlines(
                        raw / str(p["seed"]) / arm / f"40960-{bank}.jsonl"
                    )
                ]
                indicators.append(
                    np.array(
                        [[a == "interception", a != "goal"] for a in y], dtype=float
                    )
                )
            diffs.append(indicators[1] - indicators[0])
        for values, expected in zip(
            [*diffs, np.mean(diffs, axis=0)],
            stats[bank]["pairs"] + [stats[bank]["equal_pair"]],
            strict=True,
        ):
            bootstrap = 100 * w @ values
            for j, m in enumerate(("interception", "prevention")):
                check(bootstrap[:, j], expected[m]["ci95_pp"])
                count += 1
    return count


def cross(root, r):
    directory = root / r["receipt_path"]
    count = 0
    for p in ("cross", "information"):
        rows = q.read(directory / p / "landmarks.json")
        ids = sorted({x["sid"] for x in rows})
        n = len(ids)
        w = weights(
            np.random.default_rng(2104500000 + (p == "information")),
            [range(j, n, 2) for j in (0, 1)],
            n,
            20000,
        )
        scores = {}
        for c in sorted({x["cell"] for x in rows}):
            y = np.array([x["outcome"] for x in rows if x["cell"] == c])
            scores[c] = (
                100
                * (w @ np.isin(y, ["interception", "save", "miss"]).astype(float))
                / (w @ (y != "truncated").astype(float))
            )
        published = q.read(directory / p / "readback.json")["contrasts"]["all"]
        if p == "cross":
            for a in ("ppo", "sac"):
                d = np.mean(
                    [
                        scores["AA"]
                        - scores[f"{a}-s{i}.LA"]
                        - scores[f"{a}-s{i}.AL"]
                        + scores[f"{a}-s{i}.LL"]
                        for i in range(3)
                    ],
                    axis=0,
                )
                check(d, published[a + ".interaction"]["prevention"]["ci95_pp"])
                count += 1
        else:
            for a, b in (
                ("history", "current"),
                ("oracle", "current"),
                ("oracle", "history"),
            ):
                check(
                    scores[a] - scores[b],
                    published[a + "-" + b]["prevention"]["ci95_pp"],
                )
                count += 1
    return count


def strategy(root, r):
    directory = (root / r["receipt_path"]).parent
    stop = q.HERE / "receipts/r3-strategy-stopped.json"
    if (directory / "stopped.json").exists():
        ref = q.read(stop)["recovered_summary_ref"]
        summaries = json.loads(
            subprocess.check_output(["git", "-C", root, "show", ref])
        )
    else:
        summaries = q.read(directory / "summary.json")
    cfg = pinned(r, "config")
    allocation = pinned(r, "allowlist")
    count = 0
    for stage_index, (stage, spec) in enumerate(cfg["studies"].items()):
        outcomes = {}
        signs = {}
        for row in readlines(directory / (stage + ".jsonl")):
            sid = row["scenario_id"]
            outcomes[
                sid, row["keeper"], row["aim"], row["arm"], row["timing"], row["draw"]
            ] = int(row["detail"] == "goal")
            signs[sid] = row["scenario"]["start_y"] >= 0
        ids = allocation[stage]
        groups = defaultdict(list)
        for j, sid in enumerate(ids):
            groups[(sid % 2, signs[sid]) if stage == "geometry" else 0].append(j)
        w = weights(
            np.random.default_rng(cfg["rng_domains"]["bootstrap"][0] + stage_index),
            groups.values(),
            len(ids),
            cfg["bootstrap_draws"],
        ) / len(ids)
        for keeper in spec["keepers"]:

            def score(sid, aim, arm="A0", timing="fixed", draw=0):
                return outcomes[sid, keeper, aim, arm, timing, draw]

            if stage == "steering":
                differences = [
                    score(sid, "actual", "A4", "reactive")
                    - score(sid, "actual", "A2", "reactive")
                    - score(sid, "actual", "A4", "fixed")
                    + score(sid, "actual", "A2", "fixed")
                    for sid in ids
                ]
                key = keeper + "/goal/interaction"
            else:
                a, b = spec["aims"]
                differences = [
                    np.mean(
                        [
                            score(sid, b, draw=d) - score(sid, a, draw=d)
                            for d in range(spec["draws"])
                        ]
                    )
                    for sid in ids
                ]
                key = keeper + "/goal"
            check(100 * (w @ differences), summaries[stage]["contrasts"][key]["ci"])
            count += 1
    return count


def ranking(root, r):
    out = (root / r["receipt_path"]).parent
    data = defaultdict(list)
    states = {}
    for row in readlines(out / "raw/suffixes.jsonl"):
        states[row["sid"]] = (row["phase"], row["opponent"])
        data[row["sid"], str(row["seed"]), row["command"]].append(row)
    seeds = sorted(r["checkpoints"])
    ids = sorted(states)
    cells = np.zeros((len(ids), len(seeds), 2, 2))
    for j, id_ in enumerate(ids):
        for k, seed in enumerate(seeds):
            for a, b in combinations(("actor", "greedy", "hold", "rush"), 2):
                x, y = data[id_, seed, a], data[id_, seed, b]
                dup = (
                    max(
                        abs(u - v) for u, v in zip(x[0]["projected"], y[0]["projected"])
                    )
                    <= 1e-7
                )
                dq = min(x[0]["q"]) - min(y[0]["q"])
                for m, metric in enumerate(("hard", "soft")):
                    dr = np.mean([e[metric] for e in x]) - np.mean(
                        [e[metric] for e in y]
                    )
                    if not dup and abs(dr) > 1e-10 and abs(dq) > 1e-10:
                        cells[j, k, m, 1] += 1
                        cells[j, k, m, 0] += int(dq * dr > 0)
    all_groups = [
        [i for i, sid in enumerate(ids) if states[sid] == (phase, opp)]
        for phase in ("possession", "flight")
        for opp in ("direct", "dribbling")
    ]
    w = weights(
        np.random.default_rng(r["rng_domains"]["bootstrap"][0]),
        all_groups,
        len(ids),
        20000,
        True,
    )
    estimates = q.read(out / "effects.json")["estimates"]
    count = 0
    for phase in ("all", "possession", "flight"):
        ix = [
            i for i, sid in enumerate(ids) if phase == "all" or states[sid][0] == phase
        ]
        for name, table in zip(
            [*seeds, "equal_panel"],
            [*cells.transpose(1, 0, 2, 3), cells.sum(axis=1)],
            strict=True,
        ):
            for m, metric in enumerate(("hard", "soft")):
                obs = table[ix, m, :]
                y, n = obs.sum(axis=0)
                pub = estimates[name][phase]["comparisons"][metric][
                    "concordant_given_informative"
                ]
                q.require(
                    pub["numerator"] == y and pub["denominator"] == n,
                    "informative pair counts",
                )
                boot = w[:, ix] @ obs
                valid = boot[:, 1] > 0
                q.require(
                    sum(valid) == pub["defined_bootstrap_draws"],
                    "bootstrap denominator",
                )
                if valid.any():
                    check(boot[valid, 0] / boot[valid, 1], pub["ci95"])
                    count += 1
    return count


def offline_ranking(root, r):
    out = (root / r["receipt_path"]).parent
    rows = sorted(readlines(out / "panel.jsonl"), key=lambda x: x["sid"])
    stats = q.read(out / "statistics.json")
    matched = 0
    for phase in ("possession", "flight"):
        panel = [row for row in rows if row["phase"] == phase]
        groups = [
            [j for j, row in enumerate(panel) if row["opponent"] == o]
            for o in ("direct", "dribbling")
        ]
        w = weights(
            np.random.default_rng(r["rng_domains"]["bootstrap"][0]),
            groups,
            len(panel),
            10000,
        )
        for stat in stats:
            if stat["phase"] != phase:
                continue
            totals = []
            for row in panel:
                x = np.asarray(row["projected"])
                scores = row["q"][stat["model"]]
                values = row["returns"][stat["continuation"]]
                wins = 0
                eligible = 0
                for i, j in combinations(range(4), 2):
                    qdiff = scores[i] - scores[j]
                    ydiff = values[i] - values[j]
                    if (
                        np.linalg.norm(x[i] - x[j]) > 1e-6
                        and abs(qdiff) > 1e-6
                        and abs(ydiff) > 1e-6
                    ):
                        eligible += 1
                        wins += int(qdiff * ydiff > 0)
                totals.append([wins, eligible])
            sampled = w @ np.array(totals)
            ok = sampled[:, 1] > 0
            q.require(
                int(ok.sum()) == stat["bootstrap_defined"], "defined ranking samples"
            )
            if ok.any():
                check(sampled[ok, 0] / sampled[ok, 1], stat["ci"])
                matched += 1
            else:
                q.require(stat["ci"] is None, "undefined ranking ratio")
    return matched


if __name__ == "__main__":
    result = {}
    for job in sys.argv[1:]:
        (r,) = [
            e["grant"]["reviewed_reservation"]
            for e in q.events()
            if e.get("job") == job and e["kind"] == "grant"
        ]
        root = q.WORKSPACE / r["checkout"]
        result[job] = {
            "intervals_matched": {
                "r5-offline": offline,
                "r2-prefit": prefit,
                "r2-ppo": ppo,
                "r4-cross": cross,
                "r3-strategy": strategy,
                "joint-ranking": ranking,
                "r5-ranking": offline_ranking,
            }[job](root, r)
        }
    print(json.dumps(result, indent=2))
