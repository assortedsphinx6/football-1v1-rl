"""Fixed, equally weighted seed-pair analysis. Rates and AUC are in percentage points."""

import json
from collections import Counter

import numpy as np

STEPS = (0, 10240, 25600, 51200, 102400)
ARMS = ("control", "demo")
OUTCOMES = ("goal", "save", "interception", "miss")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def scores(rows, bank):
    start, stop = bank
    require([r[0] for r in rows] == list(range(start, stop)), "evaluation census")
    require(
        all(1 <= n <= 160 and o in OUTCOMES for _, n, o in rows), "evaluation outcome"
    )
    c = Counter(o for _, _, o in rows)
    return dict(
        counts={k: c[k] for k in OUTCOMES},
        interception=100 * c["interception"] / len(rows),
        prevention=100 * (len(rows) - c["goal"]) / len(rows),
        steps=sum(n for _, n, _ in rows),
    )


def cell_report(ledgers, banks):
    diag = [ledgers["diagnostic", t] for t in STEPS]
    curves = [scores(rows, banks["diagnostic"]) for rows in diag]
    initial = {sid for sid, _, o in diag[0] if o == "interception"}
    retention = []
    for rows in diag:
        now = {sid for sid, _, o in rows if o == "interception"}
        retention.append(
            dict(
                initial=len(initial),
                retained=len(initial & now),
                lost=len(initial - now),
                new_vs_initial=len(now - initial),
                fraction=len(initial & now) / len(initial) if initial else None,
            )
        )
    terminal = {
        k: scores(ledgers[k, STEPS[-1]], banks[k]) for k in ("fresh", "adaptive")
    }
    return dict(
        curve=curves,
        first_diagnostic_interception_step=next(
            (t for t, c in zip(STEPS, curves) if c["counts"]["interception"]), None
        ),
        adaptive_minus_fresh={
            k: terminal["adaptive"][k] - terminal["fresh"][k]
            for k in ("interception", "prevention")
        },
        retention=retention,
        normalized_auc={
            k: float(np.trapezoid([s[k] for s in curves], STEPS) / STEPS[-1])
            for k in ("interception", "prevention")
        },
        final_minus_initial={
            k: curves[-1][k] - curves[0][k] for k in ("interception", "prevention")
        },
        terminal=terminal,
    )


def decision(pairs):
    require(len(pairs) == 3, "requires all three pairs")
    effects = {}
    for seed, cells in pairs.items():
        c, d = (cells[a] for a in ARMS)
        effects[seed] = {
            bank: {
                k: d["terminal"][bank][k] - c["terminal"][bank][k]
                for k in ("interception", "prevention")
            }
            for bank in ("fresh", "adaptive")
        }
        for key in ("normalized_auc", "final_minus_initial"):
            effects[seed][key] = {
                k: d[key][k] - c[key][k] for k in ("interception", "prevention")
            }
    gains = [s["fresh"]["interception"] for s in effects.values()]
    mean_gain = sum(gains) / 3
    prevention = sum(s["fresh"]["prevention"] for s in effects.values()) / 3
    return dict(
        effects=effects,
        mean_fresh_interception_pp=mean_gain,
        mean_fresh_prevention_pp=prevention,
        pass_screen=mean_gain >= 5
        and sum(v > 0 for v in gains) >= 2
        and prevention >= -2,
    )


def fresh_intervals(root, pairs, bank):
    """Resample common physical IDs as blocks across all six final deterministic policies."""
    differences = []
    for pair in pairs:
        arms = []
        for arm in ARMS:
            file = root / str(pair["seed"]) / arm / f"{STEPS[-1]}-fresh.jsonl"
            rows = [json.loads(line) for line in file.read_text().splitlines()]
            scores(rows, bank)
            arms.append(
                np.array(
                    [(int(o == "interception"), int(o != "goal")) for _, _, o in rows]
                )
            )
        differences.append(arms[1] - arms[0])
    d = np.array(differences)
    require(d.shape == (3, 100, 2), "fresh interval census")
    rng = np.random.default_rng(193)
    ids = np.concatenate(
        [rng.choice(np.arange(k, 100, 2), (20000, 50)) for k in (0, 1)], axis=1
    )
    intervals = {}
    for key, values in [
        ("pooled", d.mean(axis=0)),
        *[(str(p["seed"]), v) for p, v in zip(pairs, d)],
    ]:
        lo, hi = np.quantile(100 * values[ids].mean(axis=1), [0.025, 0.975], axis=0)
        intervals[key] = {
            name: [float(a), float(b)]
            for name, a, b in zip(("interception", "prevention"), lo, hi)
        }
    return intervals
