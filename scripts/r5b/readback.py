"""Reconcile every assigned assessment and compute paired, whole-start intervals."""

import csv
from collections import Counter
from core import *


def summarize(specs, records, cfg):
    ids = [i for key in ("iid", "adaptive") for i in range(*cfg["physical_ids"][key])]
    require(
        len(set(ids)) == 300 and len(records) == 300 * len(specs), "assessment census"
    )
    endpoints = []
    table = {}
    for spec, group in zip(
        specs, np.array_split(np.arange(len(records)), len(specs)), strict=True
    ):
        obs = [records[ix] for ix in group]
        require(
            [r["sid"] for r in obs] == ids
            and all(
                r["cell"] == spec["id"]
                and r["outcome"] in pool.OUTCOMES[1:]
                and 1 <= r["steps"] <= 160
                for r in obs
            ),
            "assessment identity",
        )
        for bank, part in [("iid", obs[:200]), ("adaptive", obs[200:])]:
            c = Counter(r["outcome"] for r in part)
            endpoints.append(
                dict(cell=spec["id"], bank=bank, **{k: c[k] for k in pool.OUTCOMES[1:]})
            )
            table[spec["arm"], spec["i"], spec["j"], spec["method"], bank] = np.array(
                [r["outcome"] for r in part]
            )
    contrasts = []
    crosses = []
    rng = np.random.default_rng(cfg["rng_domains"]["bootstrap"][0])
    for bank, n in (("iid", 200), ("adaptive", 100)):
        strata = (
            [np.arange(0, n, 2), np.arange(1, n, 2)]
            if bank == "iid"
            else [np.arange(n)]
        )
        boot = np.concatenate([rng.choice(g, (10000, len(g))) for g in strata], axis=1)
        for metric, events in [
            ("prevention", ["interception", "save", "miss"]),
            ("active", ["interception", "save"]),
            ("interception", ["interception"]),
            ("save", ["save"]),
        ]:
            scores = {}
            for key, v in table.items():
                if key[-1] != bank:
                    continue
                y = np.isin(v, events)
                den = v != "truncated" if metric == "prevention" else np.ones(n, bool)
                require(
                    den.sum() > 0 and np.all(den[boot].sum(1) > 0),
                    "unresolved denominator",
                )
                scores[key[:-1]] = (
                    100 * np.r_[y.sum() / den.sum(), y[boot].sum(1) / den[boot].sum(1)]
                )
            for treatment, control in [
                ("competent", "mixed"),
                ("phase", "native"),
                ("episode", "native"),
            ]:
                paired = {}
                for method in ("bc", "iql"):
                    if not all(
                        (treatment, i, i, method) in scores
                        and (control, i, i, method) in scores
                        for i in range(3)
                    ):
                        break
                    paired[method] = np.stack(
                        [
                            scores[treatment, i, i, method]
                            - scores[control, i, i, method]
                            for i in range(3)
                        ]
                    )
                if len(paired) != 2:
                    continue
                paired["interaction"] = paired["iql"] - paired["bc"]
                for m, v in paired.items():
                    avg = v.mean(0)
                    contrasts.append(
                        dict(
                            bank=bank,
                            metric=metric,
                            arm=treatment,
                            method=m,
                            mean=avg[0],
                            seed=v[:, 0].tolist(),
                            ci=np.percentile(avg[1:], [2.5, 97.5]).tolist(),
                        )
                    )
            for method in ("bc", "iql"):
                if not all(
                    ("cross", i, j, method) in scores
                    for i in range(3)
                    for j in range(3)
                ):
                    continue
                z = np.array(
                    [
                        [scores["cross", i, j, method][0] for j in range(3)]
                        for i in range(3)
                    ]
                )
                crosses.append(
                    dict(
                        method=method,
                        bank=bank,
                        metric=metric,
                        table=z.tolist(),
                        actor_marginal=z.mean(1).tolist(),
                        row_marginal=z.mean(0).tolist(),
                        marginal_ranges=[np.ptp(z.mean(1)), np.ptp(z.mean(0))],
                        residual=(
                            z - z.mean(0) - z.mean(1)[:, None] + z.mean()
                        ).tolist(),
                    )
                )
    return dict(endpoints=endpoints, contrasts=contrasts, crossed=crosses)


def read_journal(path):
    with path.open() as f:
        while True:
            line = f.readline()
            if not line:
                return
            begin = json.loads(line)
            row = json.loads(next(f))
            require(begin == [row["cell"], row["sid"]], "begin/end alignment")
            yield row
