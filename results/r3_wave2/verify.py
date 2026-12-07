"""Independent readback from a result checkout. Only NumPy and the standard library."""

from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from itertools import product
import json
from math import atan2, hypot, radians, tan
from pathlib import Path
from statistics import NormalDist
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "evidence"
SOURCE = "7b9f01436d455f8b40e245c001a6b55d31a02447"
DETAILS = [
    "pre_release_interception",
    "on_target_save",
    "off_target_contact",
    "natural_miss",
    "goal",
    "truncated",
]
GRID = np.linspace(-3.4, 3.4, 5)


def read(p):
    return json.loads(p.read_bytes())


def digest(b):
    return sha256(b).hexdigest()


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-10, rtol=0)


def expected_target(r):
    rel = r["release"]
    if r["aim"] == "risk":
        scores = np.asarray(r["forecast"])[:, 0]
    else:
        bx, by = rel["origin"]
        kx, ky = (23.5, 0.0) if r["aim"] == "nominal" else rel["keeper"]
        scores = []
        for y in GRID:
            dx, dy = 25 - bx, y - by
            u = min(
                1.0, max(0.0, ((kx - bx) * dx + (ky - by) * dy) / (dx * dx + dy * dy))
            )
            scores.append((kx - bx - u * dx) ** 2 + (ky - by - u * dy) ** 2)
        scores = np.array(scores)
    candidates = GRID[scores >= max(scores) - 1e-12]
    return candidates[0 if r["scenario"]["target_y"] < 0 else -1]


def verify_flight(r, tag):
    shot = r["shot"]
    assert shot == (r["release"] is not None) == (r["shot_fixed"] is not None)
    assert 1 <= len(r["prefix"]) <= r["steps"] <= 160
    d = r["detail"]
    assert r["base_reward"] == (-1 if d == "goal" else 0 if d == "truncated" else 1)
    assert d == {
        "interception": DETAILS[0],
        "save": DETAILS[1] if r["on_target"] else DETAILS[2],
        "miss": DETAILS[3],
    }.get(r["outcome"], r["outcome"])
    if not shot:
        return
    rel = r["release"]
    assert len(r["prefix"]) == rel["steps"] + 1
    assert rel["intended_y"] == expected_target(r)
    bx, by = rel["origin"]
    depth = 25 - bx
    if r["sigma_degrees"]:
        u = np.random.default_rng([r["scenario_id"], tag + r["draw"]]).random()
        n = NormalDist()
        z = n.inv_cdf(n.cdf(-3) + (n.cdf(3) - n.cdf(-3)) * u)
        close(z, rel["z"])
        close(
            rel["realized_y"],
            by + depth * tan(atan2(rel["intended_y"] - by, depth) + radians(4) * z),
        )
    else:
        assert rel["z"] is None and rel["realized_y"] == rel["intended_y"]
    vx, vy = r["velocity"]
    close(hypot(vx, vy), r["scenario"]["shot_speed"])
    post = depth / vx
    side = ((12 if vy > 0 else -12) - by) / vy if vy else np.inf
    delta = min(post, side, 8 - rel["time"])
    close(r["shot_fixed"]["time"], rel["time"] + delta)
    close(r["shot_fixed"]["point"], [bx + vx * delta, by + vy * delta])
    assert r["on_target"] == (abs(rel["realized_y"]) < 3.66)
    expected = (
        "truncated"
        if delta == 8 - rel["time"] and delta < min(post, side)
        else ("goal" if delta == post and r["on_target"] else "miss")
    )
    assert r["shot_fixed"]["outcome"] == expected and (
        r["outcome"] == "save" or r["outcome"] == expected
    )
    mandatory = depth <= r["scenario"]["release_distance"] or rel["time"] >= 5
    assert r["release_reason"] == ("mandatory" if mandatory else "pressure")
    if not mandatory:
        assert r["timing"] == "reactive"
        pos = np.asarray(rel["origin"]) - rel["keeper"]
        v = np.asarray(r["incoming_ball_v"]) - rel["keeper_v"]
        t = r["trigger_ttc"]
        assert 0 < t <= 0.5 and 0 < depth <= 14 and pos @ v < 0
        close(np.linalg.norm(pos + t * v), 0.7)
    if r["switch_step"] is not None:
        assert r["bait_step"] < r["switch_step"] < rel["steps"]


def check_effect(v, idx, p):
    v = np.asarray(v)
    close(100 * v.mean(), p["pp"])
    z = np.concatenate([v[part].mean(axis=1) for part in np.array_split(idx, 50)])
    close(100 * np.quantile(z, [0.025, 0.975]), p["ci"])
    assert [int((v > 0).sum()), int((v < 0).sum()), int((v == 0).sum())] == [
        p["positive"],
        p["negative"],
        p["equal"],
    ]


def main():
    assert __debug__
    cfg = read(ROOT / "configs/r3_wave2.json")
    allow = read(HERE / "allowlist.json")
    res = read(DATA / "r7.json")
    entry = read(DATA / "entry.json")
    done = read(DATA / "stopped.json")
    release = read(DATA / "r6-release.json")
    receipt_hash = digest((DATA / "r7.json").read_bytes())
    assert (
        receipt_hash
        == "04e42a917bc5637b53d7ae22213a9ec0789f4a82bba3b7e39a7f4d54434c0378"
    )
    grant = read(DATA / "r6-grant.json")["grant"]
    acquire = read(DATA / "r6-acquire.json")
    entered = read(DATA / "r6-enter.json")
    assert (
        grant == acquire["grant"]
        and grant["reviewed_reservation"] == res
        and grant["commit"] == SOURCE
    )
    assert entry["claim"] == acquire["claim"] == entered["claim"] == release["claim"]
    assert entered["worker"][0] == release["worker_pid"] and grant["args"] == []
    assert (
        acquire["host"]["available_ram"] >= res["min_ram_bytes"]
        and acquire["host"]["disk_free"] >= res["min_disk_bytes"]
    )
    assert acquire["unix"] <= entered["unix"] <= release["unix"] <= acquire["end_unix"]
    assert grant["files"] == res["files"] and grant["cap_s"] == res["cap_s"]
    assert (
        receipt_hash
        == entry["registration_sha256"]
        == read(DATA / "r6-grant.json")["grant"]["reservation_sha256"]
    )
    assert (
        res["source_commit"] == entry["source"] == SOURCE
        and res["status"] == "registered"
    )
    assert entry["claim"] == release["claim"] == read(DATA / "r6-enter.json")["claim"]
    assert (
        release["status"] == "failed"
        and release["exit_code"] == 1
        and 0 < done["elapsed"] <= release["elapsed_s"] <= res["cap_s"] <= 3000
    )
    assert entry["weights"] == {
        k: x["reloaded_parameters_sha256"] for k, x in cfg["actors"].items()
    }
    for p, h in res["files"].items():
        assert digest((ROOT / p).read_bytes()) == h

    def data(n):
        p = DATA / n
        return (
            p.read_bytes()
            if p.exists()
            else gzip.decompress((DATA / (n + ".gz")).read_bytes())
        )

    inventory = read(DATA / "native-sha256.json")
    assert set(inventory) == {
        "attempts.jsonl",
        "geometry.jsonl",
        "risk.jsonl",
        "steering.jsonl",
        "entry.json",
        "summary.json",
        "stopped.json",
    }
    for n, h in inventory.items():
        assert digest(data("native-summary.partial" if n == "summary.json" else n)) == h
    assert done["error"] == "TypeError('Object of type int64 is not JSON serializable')"
    assert data("summary.json").startswith(data("native-summary.partial"))

    journal = iter(json.loads(l) for l in data("attempts.jsonl").splitlines())
    summary = read(DATA / "summary.json")
    steps = total = 0
    checked = {}
    for sidx, (stage, spec) in enumerate(cfg["studies"].items()):
        rows = [json.loads(l) for l in data(stage + ".jsonl").splitlines()]
        ids = allow[stage]
        group = defaultdict(list)
        paired = {}
        strata = defaultdict(list)
        latents = {}
        for sid in ids:
            rng = np.random.default_rng(sid)
            latent = dict(
                start_x=25 - rng.uniform(14, 20),
                start_y=rng.uniform(-5, 5),
                dribble_speed=rng.uniform(3, 6),
                shot_speed=rng.uniform(15, 25),
                release_distance=rng.uniform(8, 12),
                target_y=rng.uniform(-3.4, 3.4),
            )
            latents[sid] = latent
            strata[
                (sid % 2, latent["start_y"] >= 0) if stage == "geometry" else 0
            ].append(len(latents) - 1)
        if stage == "geometry":
            selected = []
            counts = Counter()
            for sid in range(*cfg["physical_ids"]["actual_candidates"]):
                rng = np.random.default_rng(sid)
                rng.random()
                key = (sid % 2, rng.uniform(-5, 5) >= 0)
                if counts[key] < 64:
                    counts[key] += 1
                    selected.append(sid)
            assert selected == ids and sorted(counts.values()) == [64] * 4
        order = product(
            ids,
            spec["keepers"],
            spec["aims"],
            spec["steering"],
            spec["timings"],
            range(spec["draws"]),
        )
        start_steps = steps
        for key, r in zip(order, rows, strict=True):
            sid, k, a, arm, t, d = key
            assert r["scenario"] == latents[sid] and key == tuple(
                r[f] for f in ("scenario_id", "keeper", "aim", "arm", "timing", "draw")
            )
            assert next(journal) == [stage, *key, steps]
            verify_flight(r, cfg["rng_domains"]["nested_noise"][0])
            c = "/".join((k, a, arm, t))
            group[c].append(r)
            paired[key] = r
            steps += r["steps"]
            total += 1
        out = summary[stage]
        assert out["completed"] == len(rows) and out["steps"] == steps - start_steps
        for c, g in group.items():
            limits = res["cells"][stage + "/" + c]
            assert (
                len(g) == limits["resets"]
                and sum(r["steps"] for r in g) <= limits["transitions"]
                and limits["fits"] == 0
            )
            p = out["cells"][c]
            count = Counter(r["detail"] for r in g)
            assert p["assigned"] == len(g) and p["outcomes"] == {
                d: count[d] for d in DETAILS
            }
            assert p["active"] == sum(count[d] for d in DETAILS[:2]) and p[
                "prevention"
            ] == sum(count[d] for d in DETAILS[:4])
            assert p["aims"] == [
                sum(r["shot"] and r["release"]["intended_y"] == a for r in g)
                for a in GRID
            ]
            for m, field in [("bait", "bait_step"), ("switch", "switch_step")]:
                assert p[m] == sum(r[field] is not None for r in g)
            assert p["pressure"] == sum(r["release_reason"] == "pressure" for r in g)
            shots = [r for r in g if r["shot"]]
            assert p["shot_fixed_goals_saved"] == sum(
                r["outcome"] == "save" and r["shot_fixed"]["outcome"] == "goal"
                for r in g
            )
            if shots:
                for f, src in (
                    ("mean_keeper_xy", "keeper"),
                    ("mean_keeper_vxy", "keeper_v"),
                    ("mean_release_xy", "origin"),
                    ("mean_release_time", "time"),
                ):
                    close(p[f], np.mean([r["release"][src] for r in shots], axis=0))
            if shots and shots[0]["forecast"] is not None:
                f = np.asarray(
                    [
                        r["forecast"][list(GRID).index(r["release"]["intended_y"])]
                        for r in shots
                    ]
                )
                y = np.asarray(
                    [
                        [r["detail"] == "goal", r["outcome"] == "save", r["on_target"]]
                        for r in shots
                    ],
                    float,
                )
                close(f.mean(axis=0), p["forecast"]["forecast"])
                close(y.mean(axis=0), p["forecast"]["observed"])
                close(((f - y) ** 2).mean(axis=0), p["forecast"]["brier"])
        rng = np.random.default_rng(cfg["rng_domains"]["bootstrap"][0] + sidx)
        idx = np.concatenate(
            [
                np.array(v)[rng.integers(len(v), size=(cfg["bootstrap_draws"], len(v)))]
                for v in strata.values()
            ],
            axis=1,
        )

        def value(r, metric):
            return int(
                r["detail"]
                in (
                    DETAILS[:2]
                    if metric == "active"
                    else DETAILS[:4] if metric == "prevention" else [metric]
                )
            )

        for k in spec["keepers"]:
            if stage == "steering":
                for arm in spec["steering"]:
                    f = [paired[i, k, "actual", arm, "fixed", 0] for i in ids]
                    r = [paired[i, k, "actual", arm, "reactive", 0] for i in ids]
                    for x, y in zip(f, r):
                        n = min(len(x["prefix"]), len(y["prefix"]))
                        assert x["prefix"][:n] == y["prefix"][:n]
                    for event in ["bait", "switch"]:
                        attr = event + "_step"
                        assert out["paired_censoring"][k + "/" + arm][
                            "lost_" + event + "_to_pressure"
                        ] == sum(
                            x[attr] is not None
                            and y[attr] is None
                            and y["release_reason"] == "pressure"
                            for x, y in zip(f, r)
                        )
                for m in ("goal", "active", "prevention"):
                    gaps = {}
                    for t in spec["timings"]:
                        gaps[t] = np.array(
                            [
                                value(paired[i, k, "actual", "A4", t, 0], m)
                                - value(paired[i, k, "actual", "A2", t, 0], m)
                                for i in ids
                            ]
                        )
                        check_effect(
                            gaps[t], idx, out["contrasts"][k + "/" + m + "/" + t]
                        )
                    check_effect(
                        gaps["reactive"] - gaps["fixed"],
                        idx,
                        out["contrasts"][k + "/" + m + "/interaction"],
                    )
            else:
                old, new = spec["aims"]
                for i in ids:
                    base = paired[i, k, old, "A0", "fixed", 0]
                    for a, d in product(spec["aims"], range(spec["draws"])):
                        r = paired[i, k, a, "A0", "fixed", d]
                        assert r["forecast"] == base["forecast"]
                        if r["shot"]:
                            assert all(
                                r["release"][q] == base["release"][q]
                                for q in ("time", "origin", "keeper", "keeper_v")
                            )
                        assert (
                            r["prefix"] == base["prefix"] and base["shot"] == r["shot"]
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
                        sum(
                            value(paired[i, k, new, "A0", "fixed", d], m)
                            - value(paired[i, k, old, "A0", "fixed", d], m)
                            for d in range(spec["draws"])
                        )
                        / spec["draws"]
                        for i in ids
                    ]
                    check_effect(v, idx, out["contrasts"][k + "/" + m])
        checked[stage] = dict(
            assignments=len(rows),
            transitions=out["steps"],
            physical_starts=len(ids),
            contrasts=len(out["contrasts"]),
        )
    assert (
        next(journal, None) is None
        and total == done["completed"] == done["resets"] == 7680
        and steps == done["steps"] <= 1228800
    )
    return dict(
        source=SOURCE,
        r7_sha256=receipt_hash,
        summary_sha256=digest(data("summary.json")),
        studies=checked,
        steps=steps,
        elapsed_worker=done["elapsed"],
        elapsed_external=release["elapsed_s"],
        native_status="failed during summary serialization",
        offline_status="reconciled from all assigned ledgers",
        learning_updates=0,
        retries=0,
    )


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
