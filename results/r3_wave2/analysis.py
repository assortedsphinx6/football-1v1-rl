"""All-assigned paired summaries. Every bootstrap unit contains one entire physical ID."""

import json
from collections import Counter, defaultdict
from itertools import product
import numpy as np
from plan import CFG, ALLOW, schedule

DETAILS = (
    "pre_release_interception",
    "on_target_save",
    "off_target_contact",
    "natural_miss",
    "goal",
    "truncated",
)
GRID = np.linspace(-3.4, 3.4, 5)


def metric(r, k):
    if k == "prevention":
        return int(r["detail"] in DETAILS[:4])
    if k == "active":
        return int(r["detail"] in DETAILS[:2])
    return int(r["detail"] == k)


def summarize(g):
    released = [r for r in g if r["shot"]]
    pressure = [r for r in g if r["release_reason"] == "pressure"]
    counts = Counter(r["detail"] for r in g)
    assert not counts.keys() - set(DETAILS)

    def avg(field):
        if not released:
            return None
        return np.mean([r["release"][field] for r in released], axis=0).tolist()

    out = dict(
        assigned=len(g),
        outcomes={k: counts[k] for k in DETAILS},
        releases=len(released),
        pressure=len(pressure),
        bait=sum(r["bait_step"] is not None for r in g),
        switch=sum(r["switch_step"] is not None for r in g),
        pressure_before_bait=sum(r["bait_step"] is None for r in pressure),
        pressure_during_bait=sum(r["steering_mode"] == "bait" for r in pressure),
        active=sum(counts[k] for k in DETAILS[:2]),
        prevention=sum(counts[k] for k in DETAILS[:4]),
        aims=[sum(r["release"]["intended_y"] == y for r in released) for y in GRID],
        mean_release_time=avg("time"),
        mean_release_xy=avg("origin"),
        mean_keeper_xy=avg("keeper"),
        mean_keeper_vxy=avg("keeper_v"),
        mean_incoming_ball_vxy=(
            np.mean([r["incoming_ball_v"] for r in released], axis=0).tolist()
            if released
            else None
        ),
        shot_fixed_goals_saved=sum(
            r["outcome"] == "save" and r["shot_fixed"]["outcome"] == "goal" for r in g
        ),
    )
    if released and released[0]["forecast"] is not None:
        scores = np.array(
            [
                r["forecast"][list(GRID).index(r["release"]["intended_y"])]
                for r in released
            ]
        )
        observed = np.array(
            [
                [r["detail"] == "goal", r["outcome"] == "save", r["on_target"]]
                for r in released
            ],
            float,
        )

        def calibration(f, y):
            return dict(
                n=len(f),
                forecast=f.mean(axis=0).tolist(),
                observed=y.mean(axis=0).tolist(),
                brier=np.mean((f - y) ** 2, axis=0).tolist(),
                bias=(f - y).mean(axis=0).tolist(),
            )

        out["forecast"] = calibration(scores, observed)
        bins = np.minimum((scores[:, 0] * 5).astype(int), 4)
        out["goal_probability_bins"] = {
            str(i): calibration(scores[bins == i], observed[bins == i])
            for i in np.unique(bins)
        }
    return out


def draws(stage, rows):
    ids = ALLOW[stage]
    strata = defaultdict(list)
    signs = {r["scenario_id"]: r["scenario"]["start_y"] >= 0 for r in rows}
    for i, sid in enumerate(ids):
        strata[(sid % 2, signs[sid]) if stage == "geometry" else 0].append(i)
    groups = list(strata.values())
    if stage == "geometry":
        assert sorted(map(len, groups)) == [64] * 4
    rng = np.random.default_rng(
        CFG["rng_domains"]["bootstrap"][0] + list(CFG["studies"]).index(stage)
    )
    return np.concatenate(
        [rng.choice(x, size=(CFG["bootstrap_draws"], len(x))) for x in groups], axis=1
    )


def paired(v, idx):
    v = np.asarray(v)
    samples = np.concatenate([v[z].mean(axis=1) for z in np.array_split(idx, 40)]) * 100
    return dict(
        pp=float(v.mean() * 100),
        ci=np.percentile(samples, [2.5, 97.5]).tolist(),
        positive=int((v > 0).sum()),
        negative=int((v < 0).sum()),
        equal=int((v == 0).sum()),
        n=len(v),
    )


def analyze_stage(stage, rows):
    spec = CFG["studies"][stage]
    groups = defaultdict(list)
    index = {}
    latents = {}
    for key, r in zip(schedule(stage), rows, strict=True):
        sid, k, aim, arm, t, d = key
        assert key == (
            r["scenario_id"],
            r["keeper"],
            r["aim"],
            r["arm"],
            r["timing"],
            r["draw"],
        )
        assert r["scenario"] == latents.setdefault(sid, r["scenario"])
        assert 1 <= r["steps"] <= 160 and 1 <= len(r["prefix"]) <= r["steps"]
        assert r["base_reward"] == (
            -1 if r["detail"] == "goal" else 0 if r["detail"] == "truncated" else 1
        )
        assert r["shot"] == (r["shot_fixed"] is not None) == (r["release"] is not None)
        if r["shot"]:
            assert r["shot_fixed"]["outcome"] == (
                r["outcome"]
                if r["outcome"] != "save"
                else ("goal" if r["on_target"] else "miss")
            )
        groups[k, aim, arm, t].append(r)
        index[key] = r
    ids = ALLOW[stage]
    idx = draws(stage, rows)
    results = {}
    censor = {}
    mismatch = {}
    for k in spec["keepers"]:
        if stage != "steering":
            arm0, arm1 = spec["aims"]
            for sid in ids:
                common = index[sid, k, arm0, "A0", "fixed", 0]
                for aim, d in product(spec["aims"], range(spec["draws"])):
                    r = index[sid, k, aim, "A0", "fixed", d]
                    assert (
                        r["prefix"] == common["prefix"] and r["shot"] == common["shot"]
                    )
                    if r["shot"]:
                        assert all(
                            r["release"][f] == common["release"][f]
                            for f in ("origin", "time", "keeper", "keeper_v")
                        )
                    else:
                        assert (r["outcome"], r["event_fraction"]) == (
                            common["outcome"],
                            common["event_fraction"],
                        )
            for m in (
                "goal",
                "prevention",
                "active",
                "natural_miss",
                "off_target_contact",
                "on_target_save",
            ):
                v = [
                    np.mean(
                        [
                            metric(index[sid, k, arm1, "A0", "fixed", d], m)
                            - metric(index[sid, k, arm0, "A0", "fixed", d], m)
                            for d in range(spec["draws"])
                        ]
                    )
                    for sid in ids
                ]
                results[k + "/" + m] = paired(v, idx)
            u, v = (groups[k, a, "A0", "fixed"] for a in spec["aims"])
            pairs = [(x, y) for x, y in zip(u, v) if x["shot"]]
            mismatch[k] = dict(
                released=len(pairs),
                changed=sum(
                    x["release"]["intended_y"] != y["release"]["intended_y"]
                    for x, y in pairs
                ),
            )
        else:
            for arm in spec["steering"]:
                pairs = [
                    (
                        index[sid, k, "actual", arm, "fixed", 0],
                        index[sid, k, "actual", arm, "reactive", 0],
                    )
                    for sid in ids
                ]
                for f, r in pairs:
                    n = min(len(f["prefix"]), len(r["prefix"]))
                    assert f["prefix"][:n] == r["prefix"][:n]
                    if r["release_reason"] != "pressure":
                        assert (
                            f["outcome"] == r["outcome"] and f["prefix"] == r["prefix"]
                        )
                censor[k + "/" + arm] = dict(
                    assigned=len(pairs),
                    fixed_bait=sum(f["bait_step"] is not None for f, r in pairs),
                    fixed_switch=sum(f["switch_step"] is not None for f, r in pairs),
                    lost_bait_to_pressure=sum(
                        f["bait_step"] is not None
                        and r["bait_step"] is None
                        and r["release_reason"] == "pressure"
                        for f, r in pairs
                    ),
                    lost_switch_to_pressure=sum(
                        f["switch_step"] is not None
                        and r["switch_step"] is None
                        and r["release_reason"] == "pressure"
                        for f, r in pairs
                    ),
                )
            for m in ("goal", "active", "prevention"):
                gaps = {}
                for t in spec["timings"]:
                    gaps[t] = np.array(
                        [
                            metric(index[sid, k, "actual", "A4", t, 0], m)
                            - metric(index[sid, k, "actual", "A2", t, 0], m)
                            for sid in ids
                        ]
                    )
                    results[k + "/" + m + "/" + t] = paired(gaps[t], idx)
                results[k + "/" + m + "/interaction"] = paired(
                    gaps["reactive"] - gaps["fixed"], idx
                )
    if stage == "risk":
        zs = {}
        for r in rows:
            if r["shot"]:
                key = (r["scenario_id"], r["draw"])
                assert r["release"]["z"] == zs.setdefault(key, r["release"]["z"])
    return dict(
        steps=sum(r["steps"] for r in rows),
        completed=len(rows),
        cells={"/".join(k): summarize(g) for k, g in groups.items()},
        contrasts=results,
        aim_changes=mismatch,
        paired_censoring=censor,
    )


def analyze(directory):
    return {
        s: analyze_stage(
            s, [json.loads(line) for line in (directory / (s + ".jsonl")).open()]
        )
        for s in CFG["studies"]
    }
