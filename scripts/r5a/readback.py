"""Read-only reconstruction of registered endpoints, composition, conflicts and contrasts."""

from collections import Counter
import itertools
import json
import numpy as np

from study import (
    RAW,
    METHODS,
    SEEDS,
    SIZES,
    cells,
    file_hash,
    load_data,
    name,
    r5,
    require,
    selected,
    tensor_hash,
    restore,
    write_json,
)


def label_conflicts(d, split):
    starts = (
        (d["step"] == 0) & (d["split"] == split) & (d["scenario_id"] < r5.BASE + 300)
    )
    pairs = {}
    for a, b in itertools.combinations(range(4), 2):
        x, y = [np.flatnonzero(starts & (d["behavior"] == k)) for k in (a, b)]
        require(
            np.array_equal(d["scenario_id"][x], d["scenario_id"][y])
            and np.array_equal(d["obs"][x], d["obs"][y]),
            "matched label states",
        )
        diff = np.linalg.norm(d["action"][x] - d["action"][y], axis=1)
        pairs[f"{r5.BEHAVIORS[a]}/{r5.BEHAVIORS[b]}"] = dict(
            starts=len(x), unequal=int((diff > 0).sum()), mean_l2=float(diff.mean())
        )
    return pairs


def evaluation():
    rows = [
        json.loads(line) for line in (RAW / "evaluation.jsonl").read_text().splitlines()
    ]
    require(len(rows) == 7200, "evaluation allocation")
    total = 0
    counts = []
    rates = {}
    for cell, (size, seed, method) in enumerate(cells()):
        ids = list(r5.IID) + list(r5.ADAPTIVE)
        outcomes = []
        for i, sid in enumerate(ids):
            o = "adaptive" if sid in r5.ADAPTIVE else r5.TRAIN_OPPONENTS[sid % 2]
            key = [size, seed, method, sid, o]
            begin, end = rows[600 * cell + 2 * i : 600 * cell + 2 * i + 2]
            require(
                begin == key + ["begin"]
                and end[:6] == key + ["end"]
                and len(end) == 8
                and 1 <= end[6] <= 160
                and end[7] in r5.OUTCOMES[1:],
                "evaluation journal",
            )
            total += end[6]
            outcomes.append(end[7])
        for bank, values in [("IID", outcomes[:200]), ("adaptive", outcomes[200:])]:
            out = np.array(values)
            rates[size, seed, method, bank] = out
            counts.append(
                dict(
                    size=size,
                    seed=seed,
                    method=method,
                    bank=bank,
                    counts=dict(Counter(values)),
                )
            )
    return total, counts, rates


def effects(rates):
    rng = np.random.default_rng(1990300500)
    report = {}
    for bank, n in [("IID", 200), ("adaptive", 100)]:
        if bank == "IID":
            groups = [np.arange(0, n, 2), np.arange(1, n, 2)]
        else:
            groups = [np.arange(n)]
        boot = np.concatenate([rng.choice(g, (10000, len(g))) for g in groups], axis=1)
        metrics = {}
        for metric, events in [
            ("prevention", ["save", "interception", "miss"]),
            ("interception", ["interception"]),
            ("save", ["save"]),
        ]:
            sample = {}
            for size, seed, method in cells():
                o = rates[size, seed, method, bank]
                num = np.isin(o, events)
                den = (o != "truncated") if metric == "prevention" else np.ones(n, bool)
                sample[size, seed, method] = np.r_[
                    100 * num.sum() / den.sum(),
                    100 * num[boot].sum(1) / den[boot].sum(1),
                ]
            deltas = {
                m: np.stack([sample[1500, s, m] - sample[300, s, m] for s in SEEDS])
                for m in METHODS
            }
            deltas["interaction"] = deltas["iql"] - deltas["bc"]
            for size in SIZES:
                deltas[f"iql_minus_bc_{size}"] = np.stack(
                    [sample[size, s, "iql"] - sample[size, s, "bc"] for s in SEEDS]
                )
            result = {}
            for key, delta in deltas.items():
                mean = delta.mean(axis=0)
                result[key] = dict(
                    pp=float(mean[0]),
                    per_seed=delta[:, 0].tolist(),
                    seed_sd=float(delta[:, 0].std(ddof=1)),
                    conditional_ci=np.percentile(mean[1:], [2.5, 97.5]).tolist(),
                )
            metrics[metric] = result
        report[bank] = metrics
    return report


def main():
    plan = r5.allow_list()
    d = load_data(1500)
    small = load_data(300)
    require(
        all(np.array_equal(v, small[k]) for k, v in r5.subset(d, plan).items()),
        "nested equality",
    )
    records = [
        json.loads(s)
        for s in (RAW / "collection/encounters.jsonl").read_text().splitlines()
    ]
    episodes = r5.check(d, plan)
    require(len(records) == 3000, "collection ledger size")
    for i, (row, ep) in enumerate(zip(plan, episodes, strict=True)):
        head = [i, row[0], row[1]]
        require(
            records[2 * i] == head + ["begin"]
            and records[2 * i + 1]
            == head + ["end", ep["rows"], r5.OUTCOMES.index(ep["outcome"])],
            "collection ledger",
        )
    fitset = json.loads((RAW / "fits.json").read_bytes())
    require(not any(fitset["calls"].values()), "offline isolation")
    for spec, (size, seed, method) in zip(fitset["fits"], cells(), strict=True):
        path = RAW / name(size, seed, method)
        require(
            json.loads((path / "fit.json").read_bytes()) == spec
            and spec["updates"] == 5000
            and spec["rows_per_update"] == 128
            and spec["dataset_manifest"] == file_hash(RAW / str(size) / "manifest.json")
            and file_hash(path / "checkpoint.pt") == spec["checkpoint"]
            and tensor_hash(restore(path / "checkpoint.pt", seed, method))
            == spec["model"],
            "checkpoint readback",
        )
    total, counts, rates = evaluation()
    by_size = {}
    for size, data in [(300, small), (1500, d)]:
        by_size[size] = dict(
            conflicts={s: label_conflicts(data, s) for s in (0, 1)},
            partitions={
                s: dict(
                    rows=int((data["split"] == s).sum()),
                    starts=len(np.unique(data["scenario_id"][data["split"] == s])),
                )
                for s in (0, 1)
            },
        )
    summary = dict(
        collection_steps=len(d["obs"]),
        evaluation_steps=total,
        counts=counts,
        contrasts=effects(rates),
        data=by_size,
    )
    path = RAW / "summary.json"
    if path.exists():
        require(
            json.loads(path.read_bytes()) == json.loads(json.dumps(summary)),
            "summary replay",
        )
    else:
        write_json(path, summary)
    files = {
        p.relative_to(RAW).as_posix(): file_hash(p)
        for p in sorted(RAW.rglob("*"))
        if p.is_file() and p.name not in ("files.json", "timing.json")
    }
    index = RAW / "files.json"
    if index.exists():
        require(json.loads(index.read_bytes()) == files, "file index replay")
    else:
        write_json(index, files)


if __name__ == "__main__":
    main()
