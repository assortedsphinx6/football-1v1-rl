"""Reconcile a completed allocation from native ledgers. Never import the simulator or train a model."""

import csv
import gzip
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
GATE = OUT.parent / "demo_init_sac"
RAW = ROOT / "artifacts/demo-init-sac-v1"
sys.path.insert(0, str(GATE))
from analysis import ARMS, OUTCOMES, STEPS, cell_report, decision, fresh_intervals


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(p, data):
    p.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def table(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def lines(p):
    return [json.loads(x) for x in p.read_bytes().splitlines()]


def main():
    receipt = read(RAW / "complete.json")
    assert not (RAW / "stopped.json").exists()
    reg = read(GATE / "registration.json")
    assert sha(GATE / "registration.json") == receipt["seal"]
    for key, h in reg["files"].items():
        assert sha(ROOT / key) == h, key
    b = reg["allocation"]
    curves = []
    costs = []
    snapshots = []
    retention = []
    endpoints = []
    cells = []
    pair_checks = []
    eval_rows = []
    training_rows = []
    bank_counts = Counter()
    bank_steps = Counter()
    reports = {}
    for pair in b["pairs"]:
        s = str(pair["seed"])
        reports[s] = {}
        arms = [RAW / s / a for a in ARMS]
        for fname in ("initial.json", "warmup.json"):
            assert (arms[0] / fname).read_bytes() == (arms[1] / fname).read_bytes()
        assert (
            read(arms[0] / "pretraining.json")["fixed_sha256"]
            == read(arms[1] / "pretraining.json")["fixed_sha256"]
        )
        pair_checks.append(
            dict(
                seed=s,
                initial=read(arms[0] / "initial.json"),
                warmup=read(arms[0] / "warmup.json"),
                initial_file_sha256=sha(arms[0] / "initial.json"),
                warmup_file_sha256=sha(arms[0] / "warmup.json"),
                critics_targets_log_temperature_sha256=read(
                    arms[0] / "pretraining.json"
                )["fixed_sha256"],
            )
        )
        for arm, folder in zip(ARMS, arms):
            key = dict(seed=s, arm=arm)
            fit = read(folder / "pretraining.json")
            assert fit["cost"]["updates"] == (2000 if arm == "demo" else 0)
            assert fit["cost"]["rows_drawn"] == 128 * fit["cost"]["updates"]
            assert (fit["postfit"] == read(folder / "initial.json")["policy"]) == (
                arm == "control"
            )
            native = read(folder / "report.json")
            train = lines(folder / "training.jsonl")
            rng = np.random.default_rng(pair["reset"])
            total = 0
            counts = Counter()
            first = None
            for step, sid, n, o in train:
                assert sid == int(rng.integers(*b["train"])) and o in OUTCOMES
                assert 1 <= n <= 160 and step == total + n <= STEPS[-1]
                total = step
                counts[o] += 1
                if first is None and o == "interception":
                    first = step
                training_rows.append([int(s), arm, step, sid, n, o])
            assert counts == Counter(native["training_outcomes"])
            assert first == native["first_training_interception"]
            assert (
                len(train) == native["completed_training_episodes"]
                and 0 <= STEPS[-1] - total < 160
            )
            ledger = {}
            for t in STEPS:
                p = read(folder / f"checkpoint-{t}.json")
                assert (
                    p["step"] == t
                    and p["updates_each"] == max(0, t - 512)
                    and p["replay_pos"] == t % 100000
                )
                upto = [r for r in train if r[0] <= t]
                assert Counter(x[3] for x in upto) == Counter(
                    p["online_training_outcomes"]
                )
                assert p["first_training_interception"] == next(
                    (x[0] for x in upto if x[-1] == "interception"), None
                )
                assert p["actor_file_sha256"] == sha(folder / f"actor-{t}.pt")
                if t == 0:
                    assert p["learner_sha256"] == fit["postfit"]
                snapshots.append(
                    dict(
                        **key,
                        **{
                            k: p[k]
                            for k in (
                                "step",
                                "updates_each",
                                "replay_pos",
                                "actual_alpha",
                                "learner_sha256",
                                "actor_file_sha256",
                            )
                        },
                    )
                )
                for bank in (
                    ("diagnostic", "fresh", "adaptive")
                    if t == STEPS[-1]
                    else ("diagnostic",)
                ):
                    rows = lines(folder / f"{t}-{bank}.jsonl")
                    ledger[bank, t] = rows
                    bank_counts[bank] += len(rows)
                    bank_steps[bank] += sum(n for _, n, _ in rows)
                    eval_rows.extend([int(s), arm, t, bank, *r] for r in rows)
            calc = cell_report(ledger, b)
            for k, v in calc.items():
                assert native[k] == v, (s, arm, k)
            reports[s][arm] = native
            initial = {i for i, n, o in ledger["diagnostic", 0] if o == "interception"}
            prev = set()
            seen = set()
            for t, v, registered in zip(STEPS, calc["curve"], calc["retention"]):
                curves.append(
                    dict(
                        **key,
                        step=t,
                        **v["counts"],
                        prevention_pp=v["prevention"],
                        interception_pp=v["interception"],
                        eval_steps=v["steps"],
                    )
                )
                now = {i for i, n, o in ledger["diagnostic", t] if o == "interception"}
                retention.append(
                    dict(
                        **key,
                        step=t,
                        **registered,
                        current=len(now),
                        first_seen_this_checkpoint=len(now - seen),
                        lost_since_previous=len(prev - now),
                        regained_after_absence=len((now & seen) - prev),
                        distinct_ever=len(seen | now),
                    )
                )
                assert registered["retained"] == len(initial & now)
                prev = now
                seen |= now
            for bank, v in calc["terminal"].items():
                endpoints.append(
                    dict(
                        **key,
                        bank=bank,
                        **v["counts"],
                        prevention_pp=v["prevention"],
                        interception_pp=v["interception"],
                        eval_steps=v["steps"],
                    )
                )
            costs.append(
                dict(
                    **key,
                    fit_updates=fit["cost"]["updates"],
                    fit_draws=fit["cost"]["rows_drawn"],
                    fit_s=fit["cost"]["elapsed_s"],
                    mean_abs_log_sigma_change=fit[
                        "mean_abs_log_std_change_on_first_64"
                    ],
                    online_steps=STEPS[-1],
                    native_updates_each=p["updates_each"],
                    native_replay_draws=p["updates_each"] * 64,
                    online_s=native["online_seconds"],
                    eval_and_snapshot_s=native["evaluation_and_snapshot_seconds"],
                )
            )
            cells.append(
                dict(
                    **key,
                    first_training_interception=first,
                    first_diagnostic_interception=calc[
                        "first_diagnostic_interception_step"
                    ],
                    resolved_training_episodes=len(train),
                    unfinished_training_rows=STEPS[-1] - total,
                    **{f"training_{k}": counts[k] for k in OUTCOMES},
                    training_interception_pp=100 * counts["interception"] / len(train),
                    **{
                        k + "_" + m: v
                        for k in (
                            "normalized_auc",
                            "final_minus_initial",
                            "adaptive_minus_fresh",
                        )
                        for m, v in calc[k].items()
                    },
                )
            )
    answer = decision(reports)
    answer["conditional_fresh_ci95_pp"] = fresh_intervals(RAW, b["pairs"], b["fresh"])
    assert answer == receipt["decision"]
    screen = []
    for panel in [*reports, "pooled"]:
        row = {"panel": panel}
        for metric in ("interception", "prevention"):
            gains = [answer["effects"][s]["fresh"][metric] for s in reports]
            effect = (
                float(np.mean(gains))
                if panel == "pooled"
                else answer["effects"][panel]["fresh"][metric]
            )
            lo, hi = answer["conditional_fresh_ci95_pp"][panel][metric]
            row.update(
                {
                    metric + "_delta_pp": effect,
                    metric + "_low_pp": lo,
                    metric + "_high_pp": hi,
                }
            )
        screen.append(row)
    table("fresh_paired_effects.csv", screen)
    rules = dict(
        mean_interception=answer["mean_fresh_interception_pp"] >= 5,
        positive_pairs=sum(row["interception_delta_pp"] > 0 for row in screen[:3]) >= 2,
        mean_prevention=answer["mean_fresh_prevention_pp"] >= -2,
    )
    assert all(rules.values()) == answer["pass_screen"]
    dump(OUT / "screen.json", dict(components=rules, pass_screen=answer["pass_screen"]))
    assert bank_counts == {"diagnostic": 3000, "fresh": 600, "adaptive": 600}
    assert sum(bank_steps.values()) == receipt["eval_steps"] <= 672000
    assert sum(r["fit_updates"] for r in costs) == receipt["supervised_updates"] == 6000
    assert (
        sum(r["fit_draws"] for r in costs) == receipt["supervised_row_draws"] == 768000
    )
    assert sum(r["online_steps"] for r in costs) == receipt["training_steps"] == 614400
    assert (
        sum(r["native_updates_each"] for r in costs)
        == receipt["native_updates_each_optimizer"]
        == 611328
    )
    for name, r in [
        ("diagnostic_curves.csv", curves),
        ("retention.csv", retention),
        ("terminal_banks.csv", endpoints),
        ("costs.csv", costs),
        ("snapshots.csv", snapshots),
        ("discovery_and_change.csv", cells),
    ]:
        table(name, r)
    native_witnesses = {
        str(path.relative_to(RAW)): path.read_text()
        for path in sorted(RAW.glob("*/*/*.json"))
    }
    (OUT / "cell_witnesses.json.gz").write_bytes(
        gzip.compress(json.dumps(native_witnesses).encode(), mtime=0)
    )
    dump(OUT / "pair_witnesses.json", pair_checks)
    for name, rows in [
        ("evaluation_rows", eval_rows),
        ("training_episodes", training_rows),
    ]:
        (OUT / (name + ".jsonl.gz")).write_bytes(
            gzip.compress(
                b"".join(
                    (json.dumps(r, separators=(",", ":")) + "\n").encode() for r in rows
                ),
                mtime=0,
            )
        )
    for name in ("complete.json", "identity.json", "launch.json"):
        shutil.copyfile(RAW / name, OUT / name)
    inventory = [
        dict(path=str(p.relative_to(RAW)), bytes=p.stat().st_size, sha256=sha(p))
        for p in sorted(RAW.rglob("*"))
        if p.is_file()
    ]
    table("raw_inventory.csv", inventory)
    dump(
        OUT / "accounting.json",
        dict(
            raw_files=len(inventory),
            raw_bytes=sum(x["bytes"] for x in inventory),
            manifest_sha256=sha(OUT / "raw_inventory.csv"),
            receipt_sha256=sha(RAW / "complete.json"),
            registration_sha256=receipt["seal"],
            eval_encounters=bank_counts,
            eval_transitions=bank_steps,
            supervised_seconds=sum(r["fit_s"] for r in costs),
            online_seconds=sum(r["online_s"] for r in costs),
            evaluation_and_snapshot_seconds=sum(
                r["eval_and_snapshot_s"] for r in costs
            ),
            elapsed_s=receipt["elapsed_s"],
            native_replay_draws=sum(r["native_replay_draws"] for r in costs),
            initial_warmup_pairs_verified=len(pair_checks),
            actor_snapshots_verified=len(snapshots),
            fixed_terminal_screen_reproduced=True,
        ),
    )


if __name__ == "__main__":
    main()
