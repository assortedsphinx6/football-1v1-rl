"""Independent saved-ledger checks for R5b. Does not import the simulator or fit code."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import subprocess

import torch

import schedule as q


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def close(actual, expected):
    q.require(abs(actual - expected) <= 1e-12, "published statistic mismatch")


def verify():
    rows = q.events()
    (acquired,) = [
        e for e in rows if e["kind"] == "acquire" and e["job"] == "r5-offline"
    ]
    (released,) = [
        e for e in rows if e["kind"] == "release" and e["claim"] == acquired["claim"]
    ]
    grant = acquired["grant"]
    r = grant["reviewed_reservation"]
    root = q.WORKSPACE / r["checkout"]
    raw = (root / r["receipt_path"]).parent
    q.require(
        sha(q.BASE / "reservations" / grant["reservation"])
        == grant["reservation_sha256"],
        "reservation",
    )

    def pinned(path):
        return subprocess.check_output(
            ["git", "-C", root, "show", r["source_commit"] + ":" + path]
        )

    for rel, h in r["files"].items():
        q.require(hashlib.sha256(pinned(rel)).hexdigest() == h, "registered source")
    for name, h in r["checkpoints"].items():
        q.require(sha(root / "artifacts/r5a-v1/1500" / name) == h, "training data")
    receipt = q.read(raw / "receipt.json")
    for name, h in receipt["files"].items():
        q.require(sha(q.safe_file(raw, name)) == h, "artifact hash")
    q.require(
        set(receipt["files"])
        == {
            p.relative_to(raw).as_posix()
            for p in raw.rglob("*")
            if p.is_file() and p.name != "receipt.json"
        },
        "file census",
    )
    fits = q.read(raw / "fitset.json")
    q.require(
        fits["guards"]
        == dict.fromkeys(
            [
                "FootballEnv.__init__",
                "FootballEnv.reset",
                "FootballEnv.step",
                "Scenario.from_id",
            ],
            0,
        ),
        "fit guards",
    )
    expected = json.loads(pinned(r["allowlist"]))
    reports = fits["fits"]
    observed = {}
    optimizers = Counter()
    for spec, fit in zip(expected[: len(reports)], reports, strict=True):
        key = spec["id"]
        q.require(all(fit[k] == v for k, v in spec.items()), "cell allocation")
        q.require(q.read(raw / key / "fit.json") == fit, "fit receipt")
        path = raw / key / "checkpoint.pt"
        q.require(sha(path) == fit["sha"], "checkpoint identity")
        opts = torch.load(path, weights_only=True, map_location="cpu")["optimizers"]
        q.require(set(opts) == set(fit["counters"]), "optimizer names")
        for name, opt in opts.items():
            counts = {int(v["step"]) for v in opt["state"].values()}
            q.require(
                counts == {5000} and fit["counters"][name] == 5000,
                "native Adam exposure",
            )
            optimizers[spec["method"] + "/" + name] += 5000
        limits = r["cells"][key]
        q.require(
            fit["native_rows"] == limits["native_row_draws"]
            and fit["extra_rows"] == limits["extra_actor_draws"],
            "row exposure",
        )
        observed[key] = fit
    q.require(
        receipt["missing"] == [s["id"] for s in expected[len(reports) :]],
        "omitted cells",
    )
    for key, fit in observed.items():
        if fit["arm"] in ("phase", "episode") and fit["method"] == "iql":
            ref = observed[f"native-{fit['i']}-{fit['j']}-iql"]
            q.require(
                all(
                    ref[k] == fit[k]
                    for k in (
                        "native_hash",
                        "initial_actor",
                        "initial_critics",
                        "final_critics",
                        "final_value",
                    )
                ),
                "critic and row parity",
            )
    ids = {bank: set(range(*bounds)) for bank, bounds in r["physical_ids"].items()}
    outcomes = defaultdict(dict)
    steps = 0
    with (raw / "assessment.jsonl").open() as f:
        for line in f:
            cell, sid = json.loads(line)
            end = json.loads(next(f))
            q.require(
                end["cell"] == cell
                and end["sid"] == sid
                and cell in observed
                and sid not in outcomes[cell],
                "unmatched or duplicate start",
            )
            q.require(1 <= end["steps"] <= 160, "horizon")
            steps += end["steps"]
            outcomes[cell][sid] = end["outcome"]
    q.require(
        set(outcomes) == set(observed)
        and all(set(v) == set.union(*ids.values()) for v in outcomes.values()),
        "paired start census",
    )
    q.require(
        steps == receipt["eval_steps"]
        and sum(map(len, outcomes.values())) == receipt["eval_encounters"],
        "evaluation exposure",
    )
    q.require(
        sum(f["native_rows"] for f in reports) == receipt["native_draws"]
        and sum(f["extra_rows"] for f in reports) == receipt["actor_extra"],
        "draw census",
    )
    results = q.read(raw / "results.json")
    for end in results["endpoints"]:
        counts = Counter(outcomes[end["cell"]][s] for s in ids[end["bank"]])
        q.require(
            all(counts[k] == v for k, v in end.items() if k not in ("bank", "cell"))
            and sum(counts.values()) == len(ids[end["bank"]]),
            "endpoint",
        )
    sds = []
    positives = {
        "prevention": {"interception", "save", "miss"},
        "active": {"interception", "save"},
        "save": {"save"},
        "interception": {"interception"},
    }
    for stat in results["contrasts"]:
        ctl = "mixed" if stat["arm"] == "competent" else "native"

        def rate(arm, i, method):
            vals = [
                outcomes[f"{arm}-{i}-{i}-{method}"][sid] for sid in ids[stat["bank"]]
            ]
            denominator = len(vals) - (
                vals.count("truncated") if stat["metric"] == "prevention" else 0
            )
            return 100 * sum(v in positives[stat["metric"]] for v in vals) / denominator

        effects = []
        for i in range(3):
            delta = {
                m: rate(stat["arm"], i, m) - rate(ctl, i, m) for m in ("iql", "bc")
            }
            effects.append(
                delta["iql"] - delta["bc"]
                if stat["method"] == "interaction"
                else delta[stat["method"]]
            )
        for a, b in zip(effects, stat["seed"], strict=True):
            close(a, b)
        close(stat["mean"], statistics.mean(effects))
        if stat["method"] == "interaction" and stat["metric"] == "prevention":
            sds.append(
                dict(
                    bank=stat["bank"],
                    arm=stat["arm"],
                    per_seed=effects,
                    seed_sd_pp=statistics.stdev(effects),
                )
            )
    return dict(
        job=r["job"],
        source=r["source_commit"],
        registration_sha256=grant["reservation_sha256"],
        native_receipt_sha256=sha(raw / "receipt.json"),
        scheduler_s=released["elapsed_s"],
        checkpoint_count=len(reports),
        adam_steps=dict(optimizers),
        fit_environment_calls=fits["guards"],
        assessment_steps=steps,
        assessment_starts=receipt["eval_encounters"],
        native_row_draws=receipt["native_draws"],
        extra_actor_draws=receipt["actor_extra"],
        missing=receipt["missing"],
        prevention_interaction=sds,
        checked_contrasts=len(results["contrasts"]),
    )


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
