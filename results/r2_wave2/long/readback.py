"""Independent ledger/custody analysis for the R2c fixed eight-cell panel, without simulator imports."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
OUTCOMES = ("interception", "save", "miss", "goal", "truncated")
CHECK = (0, 102400, 204800, 307200, 409600)


def require(v, msg):
    if not v:
        raise ValueError(msg)


def sha(path):
    with path.open("rb") as f:
        import hashlib

        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def actions(path, steps):
    require(path.stat().st_size == steps * 8, "submitted action count")
    a = np.memmap(path, dtype="<f4", mode="r", shape=(steps, 2))
    require(np.isfinite(a).all() and np.max(np.abs(a)) <= 1, "nonphysical action")
    return sha(path)


def train_ledger(path, expected_steps, seed, limits):
    seq = np.random.default_rng(seed)
    resolved = Counter()
    start = None
    end = 0
    first = None
    resets = 0
    for line in path.read_bytes().splitlines():
        row = json.loads(line)
        if row[0] == "reset":
            require(len(row) == 3 and start is None and row[1] == end, "reset ordering")
            require(row[2] == int(seq.integers(*limits)), "reset stream mismatch")
            start = row[2]
            resets += 1
        else:
            require(
                row[0] == "end"
                and len(row) == 5
                and row[2] == start
                and row[4] in OUTCOMES,
                "episode terminal ordering",
            )
            require(
                1 <= row[3] <= 160 and end + row[3] == row[1],
                "terminal transition count",
            )
            end = row[1]
            resolved[row[4]] += 1
            if first is None and row[4] == "interception":
                first = end
            start = None
    require(
        start is not None and 0 <= expected_steps - end < 160, "partial episode counter"
    )
    return dict(
        completed=dict(resolved),
        resets=resets,
        partial=expected_steps - end,
        first_interception=first,
        censored=first is None,
    )


def assess_rows(rows, banks, steps):
    groups = {}
    total = 0
    for row in rows:
        step, bank, sid, opp, n, o = row
        require(
            step in steps and bank in ("diagnostic", "fresh_iid", "fresh_adaptive"),
            "assessment cell",
        )
        require(
            opp
            == (
                "adaptive"
                if bank == "fresh_adaptive"
                else ("direct", "dribbling")[sid % 2]
            ),
            "opponent",
        )
        require(type(n) is int and 0 < n <= 160 and o in OUTCOMES, "terminal")
        group = groups.setdefault((step, bank), {})
        require(sid not in group, "duplicate start")
        group[sid] = o
        total += n
    keys = [
        (step, bank)
        for step in steps
        for bank in (
            ("diagnostic", "fresh_iid", "fresh_adaptive")
            if step in (204800, 409600)
            else ("diagnostic",)
        )
    ]
    require(set(groups) == set(keys), "missing or extra task bank")
    for (step, bank), data in groups.items():
        require(
            list(data) == list(range(*banks[bank])), "assessment ID binding or order"
        )
    return groups, total


def compare(all_groups, plan):
    """Each row of the panel is a physical start shared across algorithms, pairs and budgets."""
    result = {}
    for bank in ("fresh_iid", "fresh_adaptive"):
        ids = list(range(*plan["candidate_ids_half_open"][bank]))
        data = np.array(
            [
                [
                    [
                        [all_groups[pair["pair"], a][step, bank][sid] for sid in ids]
                        for step in (204800, 409600)
                    ]
                    for a in ("ppo", "sac")
                ]
                for pair in plan["pairs"]
            ]
        )
        cuts = (
            [np.arange(len(ids))]
            if bank == "fresh_adaptive"
            else [np.arange(i, len(ids), 2) for i in (0, 1)]
        )
        rng = np.random.Generator(np.random.PCG64(plan["bootstrap_seed"]))
        counts = np.empty((20000, len(ids)), dtype=np.int16)
        for cut in cuts:
            counts[:, cut] = rng.multinomial(
                len(cut), np.full(len(cut), 1 / len(cut)), size=20000
            )
        result[bank] = {}
        for metric in ("prevention", "interception"):
            y = (
                np.isin(data, OUTCOMES[:3])
                if metric == "prevention"
                else data == "interception"
            ).astype(float)
            per = y[:, :, 1, :] - y[:, :, 0, :]
            changes = {
                "ppo_budget_gain": per[:, 0],
                "sac_budget_gain": per[:, 1],
                "sac_minus_ppo_budget_gain": per[:, 1] - per[:, 0],
                "sac_minus_ppo_midpoint": y[:, 1, 0] - y[:, 0, 0],
                "sac_minus_ppo_endpoint": y[:, 1, 1] - y[:, 0, 1],
            }
            result[bank][metric] = {}
            for name, d in changes.items():
                arr = np.vstack([d, d.mean(axis=0)])
                draws = counts @ arr.T * (100 / len(ids))
                lows, highs = np.percentile(draws, [2.5, 97.5], axis=0, method="linear")
                result[bank][metric][name] = [
                    dict(
                        pair=pair,
                        pp=float(100 * row.mean()),
                        lo=float(lo),
                        hi=float(hi),
                    )
                    for pair, row, lo, hi in zip(
                        [1, 2, 3, 4, "equal_mean"], arr, lows, highs, strict=True
                    )
                ]
            if metric == "prevention":
                sign = np.array([[1, -1], [-1, 1]])[None, :, :, None]
                unknown = data == "truncated"
                units = 100 / (len(plan["pairs"]) * len(ids))
                point = float(100 * (y * sign).sum(axis=(1, 2)).mean())
                result[bank][metric]["unknown_primary_bounds_pp"] = [
                    point - float((unknown & (sign < 0)).sum()) * units,
                    point + float((unknown & (sign > 0)).sum()) * units,
                ]
    return result


def reconcile(root, plan):
    require(
        plan["budget"]["checkpoint_steps"] == list(CHECK) and len(plan["pairs"]) == 4,
        "registered panel",
    )
    banks = plan["candidate_ids_half_open"]
    groups = {}
    panel = {}
    initial = {}
    totals = Counter()
    for pair in plan["pairs"]:
        for algo in pair["order"]:
            p = root / f"pair-{pair['pair']}-{algo}"
            rows = [
                json.loads(x)
                for x in (p / "assessment.jsonl").read_bytes().splitlines()
            ]
            outcomes, evsteps = assess_rows(rows, banks, CHECK)
            groups[pair["pair"], algo] = outcomes
            t = plan["budget"]["training_steps_per_cell"]
            training = train_ledger(
                p / "episodes.jsonl", t, pair["resets"], banks["train"]
            )
            states = []
            for step in CHECK:
                snap = read(p / f"state-{step}.json")
                require(
                    (snap["algo"], snap["step"], snap["pair"])
                    == (algo, step, pair["pair"]),
                    "state binding",
                )
                require(
                    sha(p / f"model-{step}.zip") == snap["checkpoint_sha256"],
                    "checkpoint file hash",
                )
                if algo == "sac":
                    require(
                        snap["optimizer"]
                        == dict.fromkeys(
                            ("actor", "twin_critic", "temperature"), max(step - 512, 0)
                        ),
                        "SAC Adam",
                    )
                    require(
                        snap["replay_draws"] == 64 * max(step - 512, 0),
                        "SAC replay count",
                    )
                else:
                    updates = snap["optimizer"]["actor_value"]
                    require(
                        0 <= updates <= step * 10 // 256
                        and updates * 256 <= snap["ppo_read_rows"] <= step * 10,
                        "PPO Adam/row count",
                    )
                if step == 0:
                    h = snap["learner_sha256"]
                    require(
                        initial.setdefault((pair["init"], algo), h) == h,
                        "crossed initialization",
                    )
                states.append(snap)
            require(
                states[-1]["started"] == training["resets"]
                and states[-1]["partial_steps"] == training["partial"],
                "last training cursor",
            )
            diagnostic = {
                step: {
                    k
                    for k, v in outcomes[step, "diagnostic"].items()
                    if v == "interception"
                }
                for step in CHECK
            }
            report = dict(
                training=training,
                measurements=[
                    dict(step=s, bank=b, counts=dict(Counter(o.values())))
                    for (s, b), o in outcomes.items()
                ],
                diagnostic_retention=[
                    dict(
                        step=s,
                        count=len(diagnostic[s]),
                        retained_from_initial=len(diagnostic[s] & diagnostic[0]),
                        lost_from_initial=len(diagnostic[0] - diagnostic[s]),
                        new_vs_initial=len(diagnostic[s] - diagnostic[0]),
                        retained_from_midpoint=(
                            len(diagnostic[s] & diagnostic[204800])
                            if s >= 204800
                            else None
                        ),
                    )
                    for s in CHECK
                ],
                optimizer=states[-1]["optimizer"],
                training_seconds=states[-1]["seconds"],
                evaluation_seconds=read(p / "eval-clock.json")["seconds"],
                hashes={
                    name: sha(p / name)
                    for name in (
                        "episodes.jsonl",
                        "assessment.jsonl",
                        "eval-clock.json",
                        *(f"state-{s}.json" for s in CHECK),
                    )
                },
                checkpoint_sha256=[s["checkpoint_sha256"] for s in states],
                training_actions_sha256=actions(p / "training_actions.f32", t),
                assessment_actions_sha256=actions(
                    p / "assessment_actions.f32", evsteps
                ),
            )
            panel[p.name] = report
            totals.update(
                training_steps=t,
                assessment_steps=evsteps,
                assessment_encounters=len(rows),
            )
            totals.update(states[-1]["optimizer"])
    require(
        totals["training_steps"] == 3276800
        and totals["assessment_encounters"] == 8800
        and totals["assessment_steps"] <= 1408000,
        "fixed census",
    )
    effects = compare(groups, plan)
    return dict(
        totals=dict(totals),
        cells=panel,
        contrasts=effects,
        primary=effects["fresh_iid"]["prevention"]["sac_minus_ppo_budget_gain"][-1],
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: readback.py CLOSED_ARTIFACT_DIRECTORY")
    path = Path(sys.argv[1])
    plan = read(HERE / "plan.json")
    rebuilt = reconcile(path, plan)
    require(rebuilt == read(path / "readback.json"), "readback not reproduced")
    require(
        sha(path / "readback.json") == read(path / "complete.json")["readback_sha256"],
        "receipt mismatch",
    )
    print(json.dumps({"verified": rebuilt["totals"], "primary": rebuilt["primary"]}))
