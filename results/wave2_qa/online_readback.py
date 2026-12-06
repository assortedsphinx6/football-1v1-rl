"""Verify short R2 studies from the saved evidence without a policy or simulator."""

from collections import Counter, defaultdict
import io
import json
import statistics
import sys
import zipfile

import schedule as q
from panel_readback import near, pinned, readlines


def prefit(r, out, cfg):
    raw = out / "raw"
    complete = q.read(raw / "complete.json")
    effects = q.read(out / "effects.json")
    observed = defaultdict(dict)
    innovations = {}
    steps = Counter()
    for ep in readlines(raw / "episodes.jsonl"):
        sid, seed, mode, rep = ep["sid"], str(ep["seed"]), ep["mode"], ep["rep"]
        key = (sid, rep)
        q.require(
            key not in observed[seed, mode]
            and sid in range(*cfg["physical_ids"]["balanced"]),
            "duplicate/foreign start",
        )
        q.require(
            1 <= ep["steps"] <= 160
            and ep["opponent"] == ("direct", "dribbling")[sid % 2],
            "paired encounter",
        )
        if mode != "mean":
            q.require(
                innovations.setdefault(key, ep["noise_sha256"]) == ep["noise_sha256"],
                "shared innovations",
            )
        observed[seed, mode][key] = ep["outcome"]
        steps[seed] += ep["steps"]
    sd = {}
    for mode, reps in (("native", 3), ("half", 3), ("mean", 1)):
        per_seed = []
        for seed in cfg["actors"]:
            d = observed[seed, mode]
            q.require(
                len(d) == 64 * reps and all(rep in range(reps) for sid, rep in d),
                "mode allocation",
            )
            pct = 100 * sum(y == "interception" for y in d.values()) / len(d)
            near(pct, effects["all_starts"]["estimates"][seed][mode]["interception"])
            per_seed.append(pct)
            q.require(
                dict(eval_steps=steps[seed], eval_resets=448)
                == complete["per_cell"][seed],
                "cell counters",
            )
        sd[mode] = per_seed
    delta = [a - b for a, b in zip(sd["native"], sd["mean"], strict=True)]
    q.require(
        effects["learning_updates"] == complete["updates"] == 0
        and sum(steps.values()) == effects["simulator_steps"]
        and effects["scientific_encounters"] == 1344,
        "exposure",
    )
    q.require(
        q.digest((raw / "possession.jsonl.gz").read_bytes())
        == complete["possession_sha256"],
        "frame archive",
    )
    return dict(
        encounters=1344,
        steps=sum(steps.values()),
        updates=0,
        physical_starts=64,
        paired_interception_deltas_pp=delta,
        seed_sd_pp=statistics.stdev(delta),
    )


def ppo(r, out, cfg):
    import torch

    raw = out / "raw"
    completed = q.read(raw / "complete.json")
    totals = Counter()
    effects = defaultdict(list)
    for pair in cfg["pairs"]:
        init = []
        rates = {}
        for arm in ("control", "demo"):
            folder = raw / str(pair["seed"]) / arm
            cell = q.read(folder / "cell.json")
            i = q.read(folder / "initial.json")
            fit = i["fit"]
            init.append(
                [i[k] for k in ("initial", "rng", "online_rng")]
                + [fit[k] for k in ("critic", "actor", "log_std")]
            )
            q.require(
                i["native_updates"] == 0
                and fit["supervised_updates"] == (2000 if arm == "demo" else 0)
                and fit["supervised_row_draws"] == 128 * fit["supervised_updates"],
                "paired prefit",
            )
            totals["supervised_updates"] += fit["supervised_updates"]
            totals["supervised_rows"] += fit["supervised_row_draws"]
            cumulative = 0
            for endpoint, sid, n, y in readlines(folder / "training.jsonl"):
                cumulative += n
                q.require(
                    sid in range(*cfg["banks"]["train"])
                    and endpoint == cumulative <= 40960
                    and 1 <= n <= 160,
                    "train ledger",
                )
            q.require(
                0 <= 40960 - cumulative < 160 and cell["train_steps"] == 40960,
                "partial training episode",
            )
            totals["train_steps"] += 40960
            for step in (0, 2048, 10240, 20480, 40960):
                ck = q.read(folder / f"checkpoint-{step}.json")
                z = folder / f"model-{step}.zip"
                q.require(
                    q.digest(z.read_bytes()) == ck["model_zip_sha256"],
                    "checkpoint bytes",
                )
                with zipfile.ZipFile(z) as archive:
                    state = torch.load(
                        io.BytesIO(archive.read("policy.optimizer.pth")),
                        weights_only=True,
                        map_location="cpu",
                    )["state"]
                counts = {int(v["step"]) for v in state.values()} if state else {0}
                q.require(
                    counts == {ck["adam"]} and ck["updated_rows"] == 256 * ck["adam"],
                    "native optimizer",
                )
                if step == 40960:
                    totals["native_adam"] += ck["adam"]
                    totals["native_rows"] += ck["updated_rows"]
                for bank, counter in ck["evaluation_steps"].items():
                    rows = list(readlines(folder / f"{step}-{bank}.jsonl"))
                    q.require(
                        [x[0] for x in rows] == list(range(*cfg["banks"][bank]))
                        and sum(x[1] for x in rows) == counter,
                        "eval ledger",
                    )
                    totals["eval_steps"] += counter
                    totals["eval_encounters"] += len(rows)
                    if step == 40960:
                        rates[arm, bank] = (
                            100 * sum(x[2] == "interception" for x in rows) / len(rows)
                        )
        q.require(init[0] == init[1], "initial policy/critic or RNG identity")
        for bank in ("fresh", "adaptive"):
            delta = rates["demo", bank] - rates["control", bank]
            i = len(effects[bank])
            near(
                delta,
                completed["effects"][bank]["pairs"][i]["interception"]["estimate_pp"],
            )
            effects[bank].append(delta)
    q.require(
        all(completed["totals"][k] == v for k, v in totals.items()), "published totals"
    )
    return dict(
        actual=dict(totals),
        checkpoints=30,
        interception_delta_pp=dict(effects),
        seed_sd_pp={k: statistics.stdev(v) for k, v in effects.items()},
    )


def ranking(r, out, cfg):
    raw = out / "raw"
    manifest = q.read(raw / "shared-prefix-manifest.json")
    entry = q.read(out / "entry.json")
    q.require(
        manifest["source_commit"] == entry["source"]
        and manifest["reservation_sha256"] == entry["registration_sha256"],
        "shared-prefix provenance",
    )
    prefixes = list(readlines(raw / "prefixes.jsonl"))
    q.require(
        manifest["prefixes"] == prefixes
        and len({p["sid"] for p in prefixes}) == len(prefixes) == 64,
        "prefix census",
    )
    states = {}

    def canonical(x):
        return q.digest(
            json.dumps(
                x, separators=(",", ":"), sort_keys=True, allow_nan=False
            ).encode()
        )

    ids = set(range(*cfg["physical_ids"]["prefix"]))
    for p in prefixes:
        q.require(
            p["sid"] in ids
            and p["record_sha256"]
            == canonical({k: v for k, v in p.items() if k != "record_sha256"})
            and p["state_sha256"] == canonical(p["state"]),
            "prefix digest",
        )
        states[p["sid"]] = p["state_sha256"]
    attempts = list(readlines(raw / "prefix_attempts.jsonl"))
    q.require(
        len({x["sid"] for x in attempts}) == len(attempts)
        and all(x["sid"] in ids for x in attempts),
        "prefix attempts",
    )
    seen = set()
    steps = 0
    returns = defaultdict(list)
    for v in readlines(raw / "suffixes.jsonl"):
        key = (v["sid"], str(v["seed"]), v["command"], v["rep"])
        q.require(
            key not in seen
            and v["state_sha256"] == states[key[0]]
            and key[1] in cfg["actors"],
            "replayed prefix or duplicate",
        )
        seen.add(key)
        steps += v["steps"]
        hard = (-1 if v["outcome"] == "goal" else 1) * v["gamma"] ** (v["steps"] - 1)
        q.require(len(v["future_logp"]) == v["steps"] - 1, "fixed first command")
        soft = hard - sum(
            v["alpha"] * v["gamma"] ** j * lp
            for j, lp in enumerate(v["future_logp"], 1)
        )
        near(v["hard"], hard)
        near(v["soft"], soft)
        returns[key[1], key[2]].append(hard)
    actual = q.read(raw / "complete.json")["actual"]
    q.require(
        actual["eval_resets"] == len(attempts)
        and actual["branch_restores"] == len(seen) == 2304
        and actual["eval_steps"] == steps + sum(x["steps"] for x in attempts),
        "ranking exposure",
    )
    q.require(
        q.read(raw / "complete.json")["updates"] == 0
        and len({x[0] for x in seen}) == 48,
        "fixed panel",
    )
    return dict(
        actual=actual,
        accepted_prefixes=len(prefixes),
        scored_prefixes=48,
        manifest_sha256=q.digest((raw / "shared-prefix-manifest.json").read_bytes()),
        hard_return_by_panel={
            f"{k}/{c}": statistics.mean(v) for (k, c), v in returns.items()
        },
        updates=0,
    )


if __name__ == "__main__":
    job = sys.argv[1]
    rows = q.events()
    (a,) = [e for e in rows if e.get("job") == job and e["kind"] == "acquire"]
    (end,) = [e for e in rows if e["kind"] == "release" and e["claim"] == a["claim"]]
    q.require(end["status"] == "finished", "incomplete invocation")
    r = a["grant"]["reviewed_reservation"]
    p = q.WORKSPACE / r["checkout"] / r["receipt_path"]
    native = q.read(p)
    q.require(native["claim"] == a["claim"] and native["job"] == job, "native claim")
    for name, h in native["files"].items():
        q.require(
            q.digest(q.safe_file(p.parent, name).read_bytes()) == h, "native file"
        )
    counters = {"r2-prefit": prefit, "r2-ppo": ppo, "joint-ranking": ranking}[job](
        r, p.parent, pinned(r, "config")
    )
    print(
        json.dumps(
            dict(
                job=job,
                source=r["source_commit"],
                reservation_sha256=a["grant"]["reservation_sha256"],
                native_receipt_sha256=q.digest(p.read_bytes()),
                files=len(native["files"]),
                scheduler_s=end["elapsed_s"],
                **counters,
            ),
            indent=2,
        )
    )
