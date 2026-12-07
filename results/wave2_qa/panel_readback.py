"""Independent R4/R3 saved-record readback. Reads no simulator or model code."""

from collections import Counter, defaultdict
import hashlib
import json
import math
import statistics
import struct
import subprocess
import sys
import zipfile

import schedule as q


def near(x, y):
    q.require(math.isclose(x, y, abs_tol=1e-10, rel_tol=0), "reported statistic")


def pinned(r, key):
    return json.loads(
        subprocess.check_output(
            [
                "git",
                "-C",
                q.WORKSPACE / r["checkout"],
                "show",
                r["source_commit"] + ":" + r[key],
            ]
        )
    )


def readlines(path):
    with path.open() as f:
        yield from map(json.loads, f)


def cross(r, root, claim):
    dest = root / r["receipt_path"]
    complete = q.read(dest / "completed.json")
    q.require(
        complete["claim"] == claim and complete["updates"] == 0, "completed identity"
    )
    for name, tensor_hash in complete["model_tensors"].items():
        baseline = subprocess.check_output(
            [
                "git",
                "-C",
                root,
                "show",
                r["source_commit"] + ":results/m3_official/" + name + "/run.json",
            ]
        )
        q.require(
            json.loads(baseline)["reloaded_parameters_sha256"] == tensor_hash,
            "accepted endpoint identity",
        )
    q.require(len(complete["model_tensors"]) == 6, "frozen model census")
    assignments = pinned(r, "allowlist")
    outcomes = ("ongoing", "interception", "save", "goal", "miss", "truncated")
    result = {}
    for panel, allocated in assignments.items():
        folder = dest / panel
        raw = q.read(folder / "collection.json")
        for key, path in (
            ("traces_sha256", "traces.zip"),
            ("episodes_sha256", "episodes.jsonl"),
        ):
            q.require(
                q.digest((folder / path).read_bytes()) == raw[key], "panel archive"
            )
        landmarks = q.read(folder / "landmarks.json")
        cells = defaultdict(dict)
        possession = {}
        steps = 0
        with zipfile.ZipFile(folder / "traces.zip") as archive:
            q.require(
                len(archive.namelist())
                == len(set(archive.namelist()))
                == len(allocated),
                "trace census",
            )
            for (sid, cell), ep, landmark in zip(
                allocated, readlines(folder / "episodes.jsonl"), landmarks, strict=True
            ):
                q.require(
                    [sid, cell]
                    == [ep["sid"], ep["cell"]]
                    == [landmark["sid"], landmark["cell"]],
                    "paired allocation",
                )
                data = archive.read(ep["key"])
                n = ep["steps"]
                q.require(
                    q.digest(data) == ep["sha256"]
                    and len(data) == 395 * n
                    and 1 <= n <= 160,
                    "trace identity or horizon",
                )
                y = outcomes[data[-395 + 376]]
                q.require(
                    y != "ongoing"
                    and all(data[i + 376] == 0 for i in range(0, len(data) - 395, 395))
                    and y == landmark["outcome"],
                    "terminal",
                )
                incoming = b"".join(
                    data[i : i + 395]
                    for i in range(0, len(data), 395)
                    if struct.unpack_from("<d", data, i + 96)[0] == 0
                )
                possession[sid, cell] = q.digest(incoming)
                q.require(sid not in cells[cell], "duplicate")
                cells[cell][sid] = y
                steps += n
        n = len(allocated)
        q.require(
            raw["counters"]
            == complete["panels"][panel]["counters"]
            == [n, steps, n]
            == list(struct.unpack("<3Q", (folder / "counters.u64").read_bytes())),
            "actual counters",
        )
        readback = q.read(folder / "readback.json")
        q.require(
            steps == readback["transitions"] and n == readback["assigned"],
            "reported exposure",
        )
        parity_checks = 0
        for name, table in cells.items():
            limits = r["cells"][panel + "." + name]
            q.require(
                len(table) == limits["max_resets"] and limits["updates"] == 0,
                "cell cap",
            )
            counts = Counter(table.values())
            v = readback["cells"]["all"][name]
            q.require(
                [counts[t] for t in outcomes[1:]]
                == [
                    v[k]
                    for k in (
                        "interceptions",
                        "saves",
                        "goals",
                        "misses",
                        "truncations",
                    )
                ],
                "reported counts",
            )
            if name.endswith((".LA", ".AL")):
                target = name[:-2] + "LL" if name.endswith(".LA") else "AA"
                q.require(
                    all(
                        possession[sid, name] == possession[sid, target]
                        for sid in table
                    ),
                    "phase prefix",
                )
                parity_checks += len(table)

        def rate(cell):
            c = Counter(cells[cell].values())
            return (
                100
                * (c["save"] + c["interception"] + c["miss"])
                / (len(cells[cell]) - c["truncated"])
            )

        seed = {}
        if panel == "cross":
            for algo in ("ppo", "sac"):
                v = [
                    rate("AA")
                    - rate(f"{algo}-s{i}.AL")
                    - rate(f"{algo}-s{i}.LA")
                    + rate(f"{algo}-s{i}.LL")
                    for i in range(3)
                ]
                near(
                    statistics.mean(v),
                    readback["contrasts"]["all"][algo + ".interaction"]["prevention"][
                        "pp"
                    ],
                )
                seed[algo] = dict(seed_interaction_pp=v, sd_pp=statistics.stdev(v))
        else:
            for name in ("oracle-current", "history-current", "oracle-history"):
                plus, minus = name.split("-")
                near(
                    rate(plus) - rate(minus),
                    readback["contrasts"]["all"][name]["prevention"]["pp"],
                )
        result[panel] = dict(
            completed=n,
            steps=steps,
            prefix_comparisons=parity_checks,
            distinct_starts=len(next(iter(cells.values()))),
            prevention_interaction=seed,
        )
    return dict(
        panels=result,
        updates=0,
        endpoints=len(complete["model_tensors"]),
        native_receipt_sha256=q.digest((dest / "completed.json").read_bytes()),
    )


def strategy(r, root, claim, recovery=None):
    path = root / r["receipt_path"]
    out = path.parent
    entry = q.read(out / "entry.json")
    q.require(
        entry["source"] == r["source_commit"] and entry["claim"] == claim,
        "entry source",
    )
    if recovery:
        q.require(not path.exists(), "stopped attempt must retain absent completion")
        path = out / "stopped.json"
        complete = q.read(path)
        q.require("int64" in complete["error"], "expected native stop")
        seals = q.read(q.HERE / "receipts/r3-stopped-files.json")
        summary = json.loads(
            subprocess.check_output(["git", "-C", root, "show", recovery])
        )
    else:
        complete = q.read(path)
        q.require(
            entry["weights"] == complete["weights_after"]
            and complete["fits"] == complete["retries"] == 0,
            "frozen weights or fit",
        )
        seals = complete["files"]
        summary = q.read(out / "summary.json")
    for name, h in seals.items():
        q.require(q.digest((out / name).read_bytes()) == h, "file seal")
    cfg = pinned(r, "config")
    q.require(
        entry["weights"]
        == {k: v["reloaded_parameters_sha256"] for k, v in cfg["actors"].items()},
        "registered model identity",
    )
    ids = pinned(r, "allowlist")
    attempts = iter(readlines(out / "attempts.jsonl"))
    total = 0
    resets = 0
    result = {}
    for stage, spec in cfg["studies"].items():
        rows = {}
        scenarios = {}
        by_cell = defaultdict(Counter)
        comparable = {}
        stage_steps = 0
        starts = set(ids[stage])
        for ep in readlines(out / (stage + ".jsonl")):
            sid = ep["scenario_id"]
            key = (sid, ep["keeper"], ep["aim"], ep["arm"], ep["timing"], ep["draw"])
            q.require(
                next(attempts) == [stage, *key, total]
                and key not in rows
                and sid in starts,
                "attempt and terminal identity",
            )
            q.require(
                ep["scenario"] == scenarios.setdefault(sid, ep["scenario"]),
                "physical start",
            )
            if stage != "steering":
                pk = (sid, ep["keeper"])
                q.require(
                    ep["prefix"] == comparable.setdefault(pk, ep["prefix"]),
                    "pre-release prefix",
                )
            rows[key] = ep["detail"]
            by_cell["/".join(key[1:5])][ep["detail"]] += 1
            q.require(1 <= ep["steps"] <= 160, "horizon")
            total += ep["steps"]
            stage_steps += ep["steps"]
            resets += 1
        published = summary[stage]
        q.require(
            stage_steps == published["steps"] and len(rows) == published["completed"],
            "stage budget",
        )
        for name, c in by_cell.items():
            q.require(
                all(c[k] == v for k, v in published["cells"][name]["outcomes"].items()),
                "terminal counts",
            )
        estimates = {}
        for keeper in spec["keepers"]:
            if stage == "steering":
                v = []
                for sid in ids[stage]:

                    def goal(arm, timing):
                        return int(
                            rows[sid, keeper, "actual", arm, timing, 0] == "goal"
                        )

                    v.append(
                        goal("A4", "reactive")
                        - goal("A2", "reactive")
                        - goal("A4", "fixed")
                        + goal("A2", "fixed")
                    )
                k = keeper + "/goal/interaction"
            else:
                a, b = spec["aims"]
                v = [
                    statistics.mean(
                        int(rows[sid, keeper, b, "A0", "fixed", d] == "goal")
                        - int(rows[sid, keeper, a, "A0", "fixed", d] == "goal")
                        for d in range(spec["draws"])
                    )
                    for sid in ids[stage]
                ]
                k = keeper + "/goal"
            pub = published["contrasts"][k]
            near(100 * statistics.mean(v), pub["pp"])
            q.require(
                pub["positive"] == sum(x > 0 for x in v)
                and pub["negative"] == sum(x < 0 for x in v)
                and pub["n"] == len(v),
                "paired signs",
            )
            estimates[keeper] = pub["pp"]
        result[stage] = dict(
            resets=len(rows),
            steps=stage_steps,
            physical_starts=len(starts),
            goal_delta_pp=estimates,
            learned_panel_seed_sd_pp={
                algo: statistics.stdev(estimates[f"{algo}-s{i}"] for i in range(3))
                for algo in ("ppo", "sac")
                if all(f"{algo}-s{i}" in estimates for i in range(3))
            },
        )
    q.require(
        next(attempts, None) is None
        and resets == complete["resets"] == complete["completed"] == 7680
        and total == complete["steps"] <= 1228800,
        "total exposure",
    )

    return dict(
        stages=result,
        recovered_summary_ref=recovery,
        native_status="stopped" if recovery else "finished",
        resets=resets,
        steps=total,
        fits=0,
        native_receipt_sha256=q.digest(path.read_bytes()),
    )


if __name__ == "__main__":
    job = sys.argv[1]
    log = q.events()
    (acquire,) = [e for e in log if e.get("job") == job and e["kind"] == "acquire"]
    (release,) = [
        e for e in log if e["kind"] == "release" and e["claim"] == acquire["claim"]
    ]
    r = acquire["grant"]["reviewed_reservation"]
    root = q.WORKSPACE / r["checkout"]
    if job == "r3-strategy" and release["status"] == "failed":
        q.require(
            len(sys.argv) == 3 and release["exit_code"] == 1,
            "supply separately pinned saved-ledger summary",
        )
        results = strategy(r, root, acquire["claim"], sys.argv[2])
    else:
        q.require(release["status"] == "finished", "incomplete scientific attempt")
        results = {"r4-cross": cross, "r3-strategy": strategy}[job](
            r, root, acquire["claim"]
        )
    print(
        json.dumps(
            dict(
                job=job,
                source=r["source_commit"],
                reservation_sha256=acquire["grant"]["reservation_sha256"],
                elapsed_s=release["elapsed_s"],
                **results,
            ),
            indent=2,
        )
    )
