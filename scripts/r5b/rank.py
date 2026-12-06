"""Registered IQL proxy ranking on independently authenticated R2 prefix records."""

from collections import Counter, defaultdict
import itertools
import os
import time
import psutil
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from core import *
from static_analysis import archive_models, load_model
from football_rl.evaluation import greedy, positioning_keeper
from football_rl.env import bounded_action

NAMES = ["greedy", "rush", "native", "phase"]
CONT = ["greedy", "bc"]
TARGET = ROOT / "artifacts/r5b-ranking-v1"


def models():
    result = {}
    for name, path, sha in archive_models():
        result[name] = load_model(path, sha)
    for r in json.loads((OUT / "fitset.json").read_bytes())["fits"]:
        if r["method"] == "iql":
            result[r["id"]] = load_model(OUT / r["id"] / "checkpoint.pt", r["sha"])
    require(len(result) >= 21, "missing required paired endpoint panel")
    bc = next(
        r
        for r in json.loads((ROOT / "results/r5a/fits.json").read_bytes())["fits"]
        if r["size"] == 1500 and r["method"] == "bc" and r["seed"] == 1990300000
    )
    p = pool.RAW / "1500-1990300000-bc/checkpoint.pt"
    require(file_hash(p) == bc["checkpoint"], "BC continuation")
    m = ol.Learner("bc", 0, config()["learning"])
    m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["state"])
    return result, m.eval()


def plan(records, cfg):
    from football_rl.research.protocol import COUNTERS, Plan

    cells = {}
    for opp in ("direct", "dribbling"):
        rows = [r for r in records if r["opponent"] == opp]
        for role in ["prefix", "suffix"]:
            limits = dict.fromkeys((*COUNTERS, "branch_restores"), 0)
            if role == "prefix":
                limits.update(
                    eval_resets=len(rows),
                    eval_steps=sum(len(r["commands"]) for r in rows),
                )
            else:
                limits.update(
                    eval_steps=160 * 8 * len(rows), branch_restores=8 * len(rows)
                )
            cells[opp + "-" + role] = dict(
                variant=dict(
                    name="baseline-v1", opponent=opp, arm="A0", sigma_degrees=0
                ),
                allocations=["parent"],
                streams=["continuation"],
                limits=limits,
            )
    k = ROOT / "results/r5b/rank_config.json"
    return Plan.from_dict(
        dict(
            schema="football-research/v1",
            kind="study",
            study="r5-ranking",
            source_commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            cells=cells,
            allocations={
                "parent": dict(start=2102300000, stop=2102300128, phase="eval")
            },
            streams={"continuation": 2105550100},
            protocol=str(k.relative_to(ROOT)),
            inputs={str(k.relative_to(ROOT)): file_hash(k)},
            limits={
                key: sum(v["limits"][key] for v in cells.values()) for key in limits
            },
            min_free_bytes=2**30,
            wall_seconds=600,
        )
    )


def summarize(rankings):
    by = defaultdict(list)
    for r in rankings:
        phase = r["phase"]
        projected = np.array(r["projected"])
        for c, y in r["returns"].items():
            for model, q in r["q"].items():
                stats = Counter()
                for i, j in itertools.combinations(range(4), 2):
                    dy = y[i] - y[j]
                    dq = q[i] - q[j]
                    cat = (
                        "projected_duplicate"
                        if np.linalg.norm(projected[i] - projected[j]) <= 1e-6
                        else (
                            "both_tie"
                            if abs(dy) <= 1e-6 and abs(dq) <= 1e-6
                            else (
                                "return_tie"
                                if abs(dy) <= 1e-6
                                else (
                                    "q_tie"
                                    if abs(dq) <= 1e-6
                                    else "concordant" if dy * dq > 0 else "discordant"
                                )
                            )
                        )
                    )
                    stats[cat] += 1
                by[phase, c, model].append((r["sid"], r["opponent"], stats))
    obs = []
    for (phase, c, m), panel in by.items():
        panel.sort()
        total = sum((row[2] for row in panel), Counter())
        w, l = np.array([[r[2]["concordant"], r[2]["discordant"]] for r in panel]).T
        g = np.array([r[1] for r in panel])
        den = int((w + l).sum())
        rng = np.random.default_rng(2105550000)
        boot = np.concatenate(
            [
                rng.choice(i, (10000, len(i)))
                for o in ("direct", "dribbling")
                if len(i := np.flatnonzero(g == o))
            ],
            axis=1,
        )
        d = (w + l)[boot].sum(1)
        ok = d > 0
        obs.append(
            dict(
                phase=phase,
                continuation=c,
                model=m,
                counts=dict(total),
                informative_pairs=den,
                concordance=float(w.sum() / den) if den else None,
                bootstrap_defined=int(ok.sum()),
                ci=(
                    np.percentile(w[boot].sum(1)[ok] / d[ok], [2.5, 97.5]).tolist()
                    if ok.any()
                    else None
                ),
            )
        )
    return obs


def extraction_contrast(rows):
    out = []
    for phase in ("possession", "flight"):
        panel = sorted((r for r in rows if r["phase"] == phase), key=lambda r: r["sid"])
        if not panel:
            continue
        opp = np.array([r["opponent"] for r in panel])
        rng = np.random.default_rng(2105550000)
        boot = np.concatenate(
            [
                rng.choice(g, (10000, len(g)))
                for o in ("direct", "dribbling")
                if len(g := np.flatnonzero(opp == o))
            ],
            axis=1,
        )
        for c in CONT:
            for metric in ("return", "active", "interception", "save"):
                diffs = []
                for r in panel:
                    if metric == "return":
                        values = r["returns"][c]
                    else:
                        events = (
                            ["save", "interception"] if metric == "active" else [metric]
                        )
                        values = [100 * int(v[1] in events) for v in r["details"][c]]
                    diffs.append(values[3] - values[2])
                v = np.array(diffs)
                out.append(
                    dict(
                        phase=phase,
                        continuation=c,
                        metric=metric,
                        starts=len(v),
                        phase_minus_native=float(v.mean()),
                        ci=np.percentile(v[boot].mean(1), [2.5, 97.5]).tolist(),
                    )
                )
    return out


@torch.inference_mode()
def main():
    import football_rl

    events_dir = ROOT.parent / "coordination/wave2/scheduler/events"
    events = [json.loads(p.read_bytes()) for p in sorted(events_dir.glob("*.json"))]
    active = {e["claim"] for e in events if e["kind"] == "acquire"} - {
        e["claim"] for e in events if e["kind"] == "release"
    }
    require(len(active) == 1, "active scheduler claim")
    token = next(iter(active))
    entered = next(e for e in events if e["kind"] == "enter" and e["claim"] == token)
    claim = next(e for e in events if e["kind"] == "acquire" and e["claim"] == token)
    require(
        entered["job"] == "r5-ranking"
        and entered["worker"] == [os.getpid(), psutil.Process().create_time()]
        and claim["owner"][0] == os.getppid()
        and time.time() < claim["end_unix"],
        "foreground worker custody",
    )
    require(
        torch.get_num_threads() == torch.get_num_interop_threads() == 1,
        "one CPU thread",
    )
    cfg = json.loads((RES / "rank_config.json").read_bytes())
    dep = ROOT.parent / cfg["r7_checkout"]
    for p, h in cfg["r7_source_hashes"].items():
        require(file_hash(dep / p) == h, "R7 " + p)
    football_rl.__path__.append(str(dep / "src/football_rl"))
    from football_rl.research.lifecycle import Execution
    from football_rl.research.prefix import reconstruct, suffix

    manifest = json.loads((ROOT / cfg["manifest"]).read_bytes())
    require(
        file_hash(ROOT / cfg["manifest"]) == cfg["manifest_hash"], "prefix manifest"
    )
    require(
        manifest["reservation_sha256"] == cfg["parent_reservation"]
        and manifest["source_commit"] == cfg["parent_source"],
        "producer identity",
    )
    records = manifest["prefixes"]
    require(
        0 < len(records) <= 64
        and len({r["sid"] for r in records}) == len(records)
        and sum(len(r["commands"]) for r in records) <= 20480,
        "prefix ceiling",
    )
    require(
        all(2102300000 <= r["sid"] < 2102300128 for r in records), "parent allocation"
    )
    require(
        Counter((r["phase"], r["opponent"]) for r in records)
        == {
            (p, o): 16
            for p in ("possession", "flight")
            for o in ("direct", "dribbling")
        },
        "panel strata",
    )
    for k, h in cfg["bound_inputs"].items():
        require(file_hash(ROOT / k) == h, k)
    ms, bc = models()
    pipe = plan(records, cfg)
    TARGET.mkdir(exist_ok=False)
    run = Execution(pipe, TARGET)
    envs = {key: run.environment(key, "parent") for key in pipe.spec["cells"]}
    derived = []
    with (TARGET / "panel.jsonl").open("x", buffering=1) as log:
        for row in records:
            o = row["opponent"]
            pre, env = envs[o + "-prefix"], envs[o + "-suffix"]
            token = reconstruct(pre, row, row["record_sha256"])
            obs = pre.env._observation()
            s = torch.tensor(obs)
            g = greedy(pre.env.config)
            actions = np.stack(
                [
                    g(obs),
                    positioning_keeper(pre.env.config, "rush")(obs),
                    ms["native-0-0-iql"].actor(s).numpy(),
                    ms["phase-0-0-iql"].actor(s).numpy(),
                ]
            ).astype(np.float32)
            q = {
                k: torch.minimum(
                    *m.q_pair(m.targets, s.expand(4, -1), torch.tensor(actions))
                ).tolist()
                for k, m in ms.items()
            }
            ret = {}
            detail = {}
            for ci, c in enumerate(CONT):
                detail[c] = []
                ret[c] = []

                def cont(x, state, rng):
                    return (
                        g(x) if c == "greedy" else bc.actor(torch.tensor(x)).numpy()
                    ), state

                for ai, action in enumerate(actions):
                    steps, _, _ = suffix(
                        env,
                        token,
                        action,
                        cont,
                        None,
                        np.random.default_rng([2105550100 + ci, row["sid"]]),
                        160,
                    )
                    require(steps[-1][3] or steps[-1][4], "incomplete suffix")
                    value = sum(0.99**i * t[2] for i, t in enumerate(steps))
                    ret[c].append(value)
                    detail[c].append([len(steps), steps[-1][-1]["outcome"]])
            output = dict(
                sid=row["sid"],
                phase=row["phase"],
                opponent=o,
                state_sha256=row["state_sha256"],
                q=q,
                commands=actions.tolist(),
                projected=[bounded_action(a).tolist() for a in actions],
                returns=ret,
                details=detail,
                command_names=NAMES,
            )
            print(json.dumps(output), file=log)
            derived.append(output)
    require(
        run.actual["eval_resets"] == len(records)
        and run.actual["branch_restores"] == 8 * len(records),
        "reconstruction debits",
    )
    replay = [
        json.loads(line) for line in (TARGET / "panel.jsonl").read_text().splitlines()
    ]
    require(replay == derived, "suffix ledger")
    write_json(TARGET / "statistics.json", summarize(replay))
    write_json(TARGET / "extraction.json", extraction_contrast(replay))
    write_json(
        TARGET / "receipt.json",
        dict(
            actual=run.actual,
            cells=run.per_cell,
            states=len(records),
            file_hashes={p.name: file_hash(p) for p in TARGET.iterdir() if p.is_file()},
        ),
    )


if __name__ == "__main__":
    require(sys.argv[1:] == ["--registered-ranking"], "explicit ranking")
    main()
