"""Recompute published 95% intervals from saved whole-start outcomes on one CPU thread."""

from collections import defaultdict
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
            }[job](root, r)
        }
    print(json.dumps(result, indent=2))
