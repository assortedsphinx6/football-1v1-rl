"""Offline readback of the three prefit deployment modes on a shared physical-start panel."""

from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODES = ("mean", "native", "half")
REPEATS = {"mean": 1, "native": 3, "half": 3}
METRICS = (
    "pre_seconds",
    "pursuit_seconds",
    "approach_m_s",
    "acceleration_m_s2",
    "velocity_alignment",
    "wall_fraction",
    "min_separation_m",
    "interception",
    "prevention",
)
COMPARISONS = (("native", "mean"), ("half", "mean"), ("half", "native"))
OUTCOMES = ("interception", "save", "goal", "miss")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def _check_inputs(folder, cfg):
    import torch

    complete = json.loads((folder / "complete.json").read_bytes())
    seeds = list(cfg["actors"])
    require(
        complete["updates"] == 0
        and set(complete["weights"]) == set(seeds)
        and len(seeds) == 3,
        "actor/update census",
    )
    for seed in seeds:
        path = HERE / "prefit_actors" / (seed + ".pt")
        require(sha(path.read_bytes()) == cfg["actors"][seed], "checkpoint changed")
        state = torch.load(path, map_location="cpu", weights_only=True)
        digest = hashlib.sha256()
        for key, tensor in state.items():
            digest.update(key.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        require(
            digest.hexdigest() == complete["weights"][seed],
            "checkpoint tensor identity",
        )
    return complete, seeds


def _physical_metrics(trace):
    # Column order is time, ball xy, keeper xy, keeper velocity xy. The
    # release step itself belongs to flight; a possession contact is included.
    a = np.asarray(trace["frames"], dtype=np.float64)
    require(
        a.ndim == 2 and a.shape[1] == 7 and 1 <= len(a) <= 161 and np.isfinite(a).all(),
        "possession frame shape",
    )
    require(
        a[0, 0] == 0 and np.array_equal(a[0, 3:7], [23.5, 0, 0, 0]),
        "initial keeper state",
    )
    require(
        1 <= trace["steps"] <= 160
        and (
            (len(a) - 1 < trace["steps"])
            if trace["released"]
            else (len(a) - 1 == trace["steps"])
        ),
        "possession frame step accounting",
    )
    require(
        trace["released"] == (trace["terminal_outcome"] != "interception"),
        "possession termination",
    )
    t = a[:, 0]
    b = a[:, 1:3]
    k = a[:, 3:5]
    vel = a[:, 5:7]
    dt = np.diff(t)
    require(np.all((dt >= 0) & (dt <= 0.05 + 1e-12)), "possession frame clock")
    if trace["released"]:
        require(np.allclose(dt, 0.05, atol=1e-12, rtol=0), "full pre-release frames")
    else:
        require(
            np.allclose(dt[:-1], 0.05, atol=1e-12, rtol=0),
            "partial step before terminal contact",
        )
    rel = b - k
    dd = np.diff(rel, axis=0)
    u = np.clip(
        -np.sum(rel[:-1] * dd, axis=1) / np.maximum(np.sum(dd * dd, axis=1), 1e-30),
        0.0,
        1.0,
    )
    initial = np.linalg.norm(rel[0])
    closest = min(
        initial,
        np.min(np.linalg.norm(rel[:-1] + u[:, None] * dd, axis=1), initial=initial),
    )
    active = dt > 0
    dk = np.diff(k, axis=0)[active]
    delta = dt[active]
    speed = dk / delta[:, None]
    r = rel[:-1][active]
    closing = np.array(
        [float(v @ w) / max(np.linalg.norm(w), 1e-30) for v, w in zip(speed, r)]
    )
    duration = float(t[-1] - t[0])
    denom = max(duration, 1e-30)
    streak = longest = 0.0
    for d, c in zip(delta, closing):
        streak = streak + d if c >= 1 else 0.0
        longest = max(longest, streak)
    near_wall = np.any(
        np.isclose(k[1:], [13.0, -12.0], atol=1e-8, rtol=0)
        | np.isclose(k[1:], [24.5, 12.0], atol=1e-8, rtol=0),
        axis=1,
    )
    return dict(
        pre_seconds=duration,
        pursuit_seconds=longest,
        approach_m_s=np.maximum(closing, 0) @ delta / denom,
        acceleration_m_s2=np.linalg.norm(np.diff(vel, axis=0)[active], axis=1).sum()
        / denom,
        velocity_alignment=(closing / np.maximum(np.linalg.norm(speed, axis=1), 1e-30))
        @ delta
        / denom,
        wall_fraction=dt[near_wall].sum() / denom,
        min_separation_m=closest,
    )


def _check_frames(folder, complete, rows):
    from r1_bounds import possession, status

    path = folder / "possession.jsonl.gz"
    require(
        sha(path.read_bytes()) == complete["possession_sha256"],
        "compressed possession frame custody",
    )
    certificates = {}
    nframes = 0
    released_paths = {}
    with gzip.open(path, "rt") as f:
        for line, row in zip(f, rows, strict=True):
            tr = json.loads(line)
            require(
                all(tr[k] == row[k] for k in ("sid", "seed", "mode", "rep", "steps"))
                and tr["terminal_outcome"] == row["outcome"],
                "trace assignment",
            )
            metrics = _physical_metrics(tr)
            require(
                all(
                    np.isclose(y, row[k], atol=1e-11, rtol=1e-11)
                    for k, y in metrics.items()
                ),
                "derived possession metric",
            )
            nframes += len(tr["frames"])
            if tr["released"]:
                sid = tr["sid"]
                balls = np.asarray(tr["frames"])[:, 1:3]
                if sid in released_paths:
                    require(
                        np.array_equal(balls, released_paths[sid]),
                        "different nonreactive ball paths",
                    )
                else:
                    released_paths[sid] = balls
                    lo, hi, *_ = possession(balls)
                    certificates[sid] = (lo, hi, status(lo, hi))
    return nframes, certificates


def _check_ledger(folder, cfg, seeds, complete):
    first, stop = cfg["physical_ids"]["balanced"]
    n = stop - first
    require(n == 64 and first % 2 == 0, "registered population")
    indexed = {}
    counts = Counter()
    steps = Counter()
    observed = Counter()
    outcomes = Counter()
    rows = file_rows(folder / "episodes.jsonl")
    nframes, certificates = _check_frames(folder, complete, rows)
    for row in rows:
        sid, seed, mode, rep = [row[k] for k in ("sid", "seed", "mode", "rep")]
        i = sid - first
        require(
            0 <= i < n
            and seed in seeds
            and mode in REPEATS
            and rep in range(REPEATS[mode]),
            "unassigned encounter",
        )
        require(row["opponent"] == ("direct", "dribbling")[i % 2], "opponent binding")
        key = (i, seed, mode, rep)
        require(key not in indexed, "duplicate encounter")
        require(
            1 <= row["steps"] <= 160 and row["outcome"] in OUTCOMES,
            "episode outcome/horizon",
        )
        require(
            row["interception"] == int(row["outcome"] == "interception")
            and row["prevention"] == int(row["outcome"] != "goal"),
            "outcome scoring",
        )
        expected = None
        if mode != "mean":
            z = (
                np.random.default_rng([cfg["rng_domains"]["innovations"][0] + i, rep])
                .standard_normal((160, 2))
                .astype("<f4")
            )
            expected = sha(z.tobytes())
        require(row["noise_sha256"] == expected, "innovation identity")
        v = np.asarray([row[k] for k in METRICS], dtype=float)
        require(
            np.isfinite(v).all() and np.all(v[[0, 1, 2, 3, 5, 6]] >= 0),
            "physical metrics",
        )
        require(
            row["pursuit_seconds"] <= row["pre_seconds"] + 1e-9
            and -1.0 - 1e-9 <= row["velocity_alignment"] <= 1.0 + 1e-9
            and row["wall_fraction"] <= 1.0 + 1e-9,
            "bounded metrics",
        )
        indexed[key] = v
        counts[seed] += 1
        steps[seed] += row["steps"]
        observed[sid] += row["interception"]
        outcomes[seed, mode, row["outcome"]] += 1
    require(
        len(indexed) == 1344 and set(complete["per_cell"]) == set(seeds),
        "encounter census",
    )
    for seed in seeds:
        require(
            complete["per_cell"][seed]
            == dict(eval_resets=counts[seed], eval_steps=steps[seed])
            and counts[seed] == 448,
            "per-actor consumption",
        )
    paths = file_rows(folder / "opportunities.jsonl")
    require(
        len(paths) == 64 and {p["sid"] for p in paths} == set(range(first, stop)),
        "opportunity census",
    )
    statuses = {}
    for p in paths:
        sid = p["sid"]
        lo = p["lower"]
        hi = p["upper"]
        require(
            p["opponent"] == ("direct", "dribbling")[(sid - first) % 2],
            "opportunity opponent",
        )
        if lo is None or hi is None:
            require(
                lo is None and hi is None and observed[sid] == 21,
                "absent release-path certificate",
            )
            category = "all-intercepted"
        else:
            require(np.isfinite([lo, hi]).all() and lo <= hi + 1e-7, "bound order")
            category = (
                "impossible"
                if lo > 0.7 + 1e-7
                else ("feasible" if hi < 0.7 - 1e-7 else "unresolved")
            )
            require(
                category != "impossible" or observed[sid] == 0,
                "interception contradicts lower bound",
            )
        require(p["status"] == category, "opportunity classification")
        if category != "all-intercepted":
            require(
                certificates[sid] == (lo, hi, category), "recomputed opportunity bounds"
            )
        else:
            require(sid not in certificates, "all-intercepted path")
        statuses[sid] = category
    matrix = np.array(
        [
            [
                [
                    np.mean([indexed[i, s, m, r] for r in range(REPEATS[m])], axis=0)
                    for m in MODES
                ]
                for s in seeds
            ]
            for i in range(n)
        ]
    )
    matrix[:, :, :, -2:] *= 100
    return matrix, statuses, observed, outcomes, steps, nframes


def _weights(ids, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    n = len(ids)
    weights = np.zeros((20000, n))
    for parity in (0, 1):
        js = np.flatnonzero(ids % 2 == parity)
        if len(js):
            weights[:, js] = rng.multinomial(
                len(js), np.full(len(js), 1 / len(js)), size=20000
            )
    return weights / n


def _report(matrix, ids, seeds, metrics, bootstrap_seed):
    if not len(ids):
        return dict(physical_starts=0, estimates=None, contrasts=None)
    weights = _weights(ids, bootstrap_seed)
    panels = dict(zip(seeds, (matrix[:, j] for j in range(len(seeds)))))
    panels["equal_actor"] = matrix.mean(axis=1)
    estimates = {}
    contrasts = {}
    for name, cells in panels.items():
        means = cells.mean(axis=0)
        estimates[name] = {
            mode: {m: float(v) for m, v in zip(metrics, means[j])}
            for j, mode in enumerate(MODES)
        }
        contrasts[name] = {}
        for a, b in COMPARISONS:
            diff = cells[:, MODES.index(a)] - cells[:, MODES.index(b)]
            lo, hi = np.percentile(weights @ diff, [2.5, 97.5], axis=0, method="linear")
            contrasts[name][a + "_minus_" + b] = {
                m: dict(estimate=float(y), ci95=[float(l), float(h)])
                for m, y, l, h in zip(metrics, diff.mean(axis=0), lo, hi)
            }
    return dict(physical_starts=len(ids), estimates=estimates, contrasts=contrasts)


def analyze(folder, cfg):
    """Reconcile final ledgers, actor identities, coupled noise and physical-start intervals."""
    folder = Path(folder)
    complete, seeds = _check_inputs(folder, cfg)
    matrix, statuses, observed, counts, steps, nframes = _check_ledger(
        folder, cfg, seeds, complete
    )
    ids = np.arange(*cfg["physical_ids"]["balanced"])
    bootstrap = cfg["rng_domains"]["bootstrap"][0]
    feasible = np.array([statuses[i] == "feasible" for i in ids])
    disposition = dict(Counter(statuses.values()))
    populations = {
        k: [int(i) for i in ids if statuses[i] == k]
        for k in ("feasible", "unresolved", "impossible", "all-intercepted")
    }
    return dict(
        raw_sha256={
            f: sha((folder / f).read_bytes())
            for f in (
                "episodes.jsonl",
                "opportunities.jsonl",
                "possession.jsonl.gz",
                "complete.json",
            )
        },
        scientific_encounters=1344,
        possession_frames_verified=nframes,
        simulator_steps=sum(steps.values()),
        learning_updates=0,
        actor_hashes=cfg["actors"],
        serialized_unchanged_actor_weights=complete["weights"],
        observed_outcomes={
            s: {m: {o: counts[s, m, o] for o in OUTCOMES} for m in MODES} for s in seeds
        },
        opportunities=dict(
            counts=disposition,
            physical_ids=populations,
            empirical_interception_witness_ids=[int(i) for i in ids if observed[i] > 0],
        ),
        all_starts=_report(matrix, ids, seeds, METRICS, bootstrap),
        feasible_utilization=_report(
            matrix[feasible][:, :, :, [-2]],
            ids[feasible],
            seeds,
            ["interception"],
            bootstrap,
        ),
        units="Episode means; time in seconds, closing speed in m/s, acceleration in m/s², wall and alignment as fractions, distance in metres. Interception, utilization and prevention in percent; differences in percentage points.",
        bootstrap=dict(
            draws=20000,
            seed=bootstrap,
            unit="physical start, stratified by opponent; all replicate trajectories and actors paired",
            opportunity_population="conditional on analytically certified feasible starts only; null for an empty subset",
        ),
    )


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("config", type=Path)
    args = cli.parse_args()
    print(
        json.dumps(
            analyze(args.folder, json.loads(args.config.read_bytes())),
            indent=2,
            allow_nan=False,
        )
    )
