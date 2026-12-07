"""Verify a completed protected SAC allocation from immutable inputs and saved files.

Run from the R6 checkout in its pinned CPU environment after scheduler release.
This module never imports the scientific driver, simulator or learning algorithms.
"""

from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wave2_qa"))
import schedule as q
from ledger_readback import verify

JOB = "r2-sac-long"
R7 = "8f787b3b27249b12af014e09f6fb3385006b40495b3506c79f1cdee35df6250c"
GREEN = "b5cd41654d82a5b7e498fed40168ce69d8515582b3f0a768aedc04fceb7410ee"
OUTCOMES = ("interception", "save", "miss", "goal")
METRICS = ("interception", "prevention", "active_defense")
ARMS = ("ordinary", "auxiliary")


def sha(path):
    return q.digest(path.read_bytes())


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def verify_inputs(reservation, root):
    prior = q.WORKSPACE / reservation["prior_checkout"]
    seal = root / reservation["registration"]
    reg = q.read(seal)
    q.require(sha(seal) == q.SAC_SEAL, "native seal")
    q.require(reg["banks"] == reservation["physical_ids"], "native bank assignment")
    q.require(reg["rng_domains"] == reservation["rng_domains"], "native RNG assignment")
    for repo, commit, folder, files in [
        (root, q.SAC_SOURCE, seal.parent, reg["sources"]),
        (prior, reg["prior_commit"], prior, reg["prior_files"]),
    ]:
        for name, expected in files.items():
            path = folder / name
            ref = commit + ":" + path.relative_to(repo).as_posix()
            raw = subprocess.check_output(["git", "-C", repo, "show", ref])
            q.require(sha(path) == q.digest(raw) == expected, "custody: " + name)
    demo = prior / "results/m4_dataset/transitions.npz"
    with np.load(demo, allow_pickle=False) as data:
        selection = data["split"] == 0
        counts = [
            int(np.count_nonzero(selection & (data["behavior"] == b))) for b in (0, 1)
        ]
    q.require(counts == [3483, 1711], "eligible greedy and Rush rows")
    return reg, dict(
        prior_commit=reg["prior_commit"],
        prior_files=len(reg["prior_files"]),
        native_sources=len(reg["sources"]),
        dataset_sha256=sha(demo),
        eligible_train_rows=counts,
    )


def train_log(cell, pair, bounds, stop):
    rows = lines(cell / "training.jsonl")
    previous = 0
    reset = np.random.default_rng(pair["reset"])
    for end, scenario, length, outcome in rows:
        q.require(
            outcome in OUTCOMES and 1 <= length <= 160 and end == previous + length,
            "terminal training record",
        )
        q.require(scenario == reset.integers(*bounds), "paired training reset stream")
        previous = end
    q.require(0 <= stop - previous < 160, "unfinished final training episode")
    return rows


def actor_state(path, witness):
    q.require(sha(path) == witness["actor_sha"], "actor file identity")
    tensors = torch.load(path, map_location="cpu", weights_only=True)
    digest = hashlib.sha256()
    for tensor in tensors.values():
        q.require(torch.isfinite(tensor).all().item(), "actor tensor")
        digest.update(tensor.contiguous().numpy().tobytes())
    q.require(
        digest.hexdigest()
        == witness["actor_tensor_sha"]
        == witness["monitor"]["actor_sha256"],
        "actor tensor identity",
    )
    return tensors


def verify_endpoint(cell, actor, updates, step):
    path = cell / "final.pt"
    q.require(sha(path) == q.read(cell / "final_hash.json")["sha256"], "final file")
    state = torch.load(path, map_location="cpu", weights_only=True)
    q.require(
        state["online_steps"] == step and state["native_updates"] == updates,
        "final training clocks",
    )
    for key in ("actor_adam", "critic_adam", "alpha_adam"):
        clocks = {int(p["step"].item()) for p in state[key]["state"].values()}
        q.require(clocks == {updates}, "final optimizer clock " + key)
    for name, tensor in actor.items():
        q.require(torch.equal(state["policy"]["actor." + name], tensor), "final actor")
    for component in ("critic.", "critic_target."):
        q.require(any(k.startswith(component) for k in state["policy"]), component)
    return sha(path)


def evaluate_file(cell, step, bank, bounds):
    rows = lines(cell / f"{step}-{bank}.jsonl")
    q.require([r[0] for r in rows] == list(range(*bounds)), "evaluation assignments")
    for _, length, outcome, seconds, closing, wall in rows:
        q.require(
            1 <= length <= 160
            and outcome in OUTCOMES
            and np.isfinite([seconds, closing, wall]).all()
            and 0 <= wall <= seconds,
            "invalid terminal evaluation",
        )
    output = np.array(
        [
            [o == "interception", o != "goal", o in ("interception", "save")]
            for _, _, o, *_ in rows
        ],
        dtype=int,
    )
    return output, sum(row[1] for row in rows)


def verify_cell(cell, pair, arm, reg, limits, total):
    steps = reg["steps"]
    before = total.copy()
    training = train_log(cell, pair, reg["banks"]["train"], steps[-1])
    report = q.read(cell / "report.json")
    supervision = q.read(cell / "supervision.json")
    q.require(
        supervision == report["supervision"]
        and supervision["updates"] == 2000
        and supervision["rows_drawn"] == 256000,
        "prefit accounting",
    )
    total.update(
        prefit_batches=supervision["updates"], prefit_draws=supervision["rows_drawn"]
    )
    checkpoint_hashes = {}
    curve = []
    terminal = {}
    aux_hash = hashlib.sha256()
    aux_rng = np.random.default_rng(pair["aux"])
    previous = 0
    for step in steps:
        ck = q.read(cell / f"checkpoint-{step}.json")
        monitor = ck["monitor"]
        n = max(0, step - 512)
        q.require(
            ck["step"] == step == monitor["replay_transitions"]
            and n == monitor["native_updates"]
            and 64 * n == monitor["replay_row_draws"],
            "replay exposure",
        )
        state = ck["evaluation_state"]
        q.require(
            state["replay_pos"] == step % 100000
            and state["replay_full"] == (step >= 100000),
            "replay position",
        )
        q.require(
            ck["updates"]
            == monitor["optimizer_steps"]
            == dict.fromkeys(("actor", "critic", "alpha"), n),
            "optimizer exposure",
        )
        for grad in monitor["gradient_l2"].values():
            q.require(
                grad["count"] == n // 128
                and np.isfinite([grad["sum_l2"], grad["max_l2"]]).all(),
                "sampled gradient census",
            )
        auxiliary = monitor["auxiliary"]
        batches = n if arm == "auxiliary" else 0
        q.require(
            auxiliary["batches"] == batches and auxiliary["row_draws"] == 128 * batches,
            "auxiliary exposure",
        )
        if arm == "auxiliary":
            remaining = batches - previous
            while remaining:
                chunk = min(remaining, 2048)
                draws = aux_rng.integers(5194, size=128 * chunk, dtype=np.int64)
                aux_hash.update(draws.astype("<i8", copy=False).tobytes())
                remaining -= chunk
            q.require(
                aux_hash.hexdigest() == auxiliary["row_index_sha256"],
                "demo row index stream",
            )
            previous = batches
        outcomes = Counter(row[3] for row in training if row[0] <= step)
        q.require(dict(outcomes) == ck["training_outcomes"], "training outcomes")
        first = next(
            (t for t, _, _, o in training if t <= step and o == "interception"), None
        )
        q.require(ck["first_interception"] == first, "first training interception")
        exposure = monitor["interception_exposures"]
        q.require(
            [(e["transition"], e["scenario_id"]) for e in exposure]
            == [(t, s) for t, s, _, o in training if t <= step and o == "interception"],
            "interception replay tags",
        )
        actor = actor_state(cell / f"actor-{step}.pt", ck)
        checkpoint_hashes[str(step)] = ck["actor_sha"]
        for bank in (
            ("diagnostic", "fresh", "adaptive")
            if step == steps[-1]
            else ("diagnostic",)
        ):
            flags, nsteps = evaluate_file(cell, step, bank, reg["banks"][bank])
            total.update(eval_encounters=len(flags), eval_steps=nsteps)
            interception, prevention, active = map(int, flags.sum(axis=0))
            census = dict(
                interception=interception,
                save=active - interception,
                miss=prevention - active,
                goal=len(flags) - prevention,
            )
            rates = dict(
                interception=100 * interception / len(flags),
                prevention=100 * prevention / len(flags),
            )
            scores = dict(counts=census, steps=nsteps, **rates)
            if bank == "diagnostic":
                curve.append(rates)
                q.require(
                    scores == report["curve"][steps.index(step)], "diagnostic rates"
                )
                hits = set(np.flatnonzero(flags[:, 0]))
                if step == 0:
                    initial = hits
                retention = report["retention"][steps.index(step)]
                q.require(
                    (
                        retention["initial"],
                        retention["retained"],
                        retention["lost"],
                        retention["new_vs_initial"],
                    )
                    == (
                        len(initial),
                        len(initial & hits),
                        len(initial - hits),
                        len(hits - initial),
                    ),
                    "diagnostic retention",
                )
            else:
                terminal[bank] = flags
                q.require(scores == report["terminal"][bank], "terminal rates")
    for metric in ("interception", "prevention"):
        area = (
            sum(
                (b[metric] + a[metric]) * (right - left) / 2
                for a, b, left, right in zip(
                    curve[:-1], curve[1:], steps[:-1], steps[1:], strict=True
                )
            )
            / steps[-1]
        )
        np.testing.assert_allclose(
            area, report["normalized_auc"][metric], atol=1e-10, rtol=0
        )
    final = verify_endpoint(cell, actor, n, step)
    total.update(
        online_steps=step,
        replay_draws=monitor["replay_row_draws"],
        aux_batches=batches,
        aux_draws=128 * batches,
        **ck["updates"],
    )
    actual = dict(
        train_steps=step,
        train_resets=len(training) + 1,
        eval_steps=total["eval_steps"] - before["eval_steps"],
        eval_resets=total["eval_encounters"] - before["eval_encounters"],
        actor_updates=n,
        critic_updates=n,
        temperature_updates=n,
        auxiliary_batches=batches,
        auxiliary_rows=128 * batches,
        replay_rows=monitor["replay_row_draws"],
        supervised_rows=supervision["rows_drawn"],
        supervised_updates=supervision["updates"],
    )
    q.require(
        actual.keys() == limits.keys()
        and all(actual[k] <= v for k, v in limits.items()),
        "R7 cell maximum",
    )
    return terminal, dict(
        final_sha256=final,
        actors=checkpoint_hashes,
        actual=actual,
        rates_percent={
            bank: dict(zip(METRICS, (flags.mean(axis=0) * 100).tolist(), strict=True))
            for bank, flags in terminal.items()
        },
        training_episodes=len(training),
        first_training_interception=ck["first_interception"],
        online_s=ck["online_seconds"],
        eval_s=ck["eval_seconds"],
        sampled_gradients=monitor["gradient_l2"],
        final_auxiliary=auxiliary,
    )


def compare(effects, native, seed, stratified):
    # Physical starts are the resampling units. Draw shared integer frequencies
    # once so every policy and every trained pair uses exactly the same starts.
    x = np.stack(effects)
    n = x.shape[1]
    rng = np.random.default_rng(seed)
    if stratified:
        ix = np.column_stack(
            [rng.choice(np.arange(k, n, 2), (20000, n // 2)) for k in (0, 1)]
        )
    else:
        ix = rng.integers(n, size=(20000, n))
    weights = np.zeros((len(ix), n), dtype=np.int16)
    np.add.at(weights, (np.arange(len(ix))[:, None], ix), 1)
    results = []
    for block, expected in zip([*x, x.mean(axis=0)], native, strict=True):
        values = block.mean(axis=0) * 100
        ci = np.percentile(weights @ block / n * 100, [2.5, 97.5], axis=0)
        for i, key in enumerate(METRICS):
            np.testing.assert_allclose(
                [values[i], *ci[:, i]],
                [expected[key]["effect_pp"], *expected[key]["ci95"]],
                atol=1e-10,
                rtol=0,
            )
        results.append(
            {
                key: dict(pp=float(values[i]), conditional_ci95=ci[:, i].tolist())
                for i, key in enumerate(METRICS)
            }
        )
    return results


def main():
    rows = q.events()
    queue = verify(rows)
    claims = [c for c in queue["claims"] if c["job"] == JOB]
    q.require(
        len(claims) == 1
        and claims[0]["status"] == "finished"
        and claims[0]["exit_code"] == 0
        and claims[0]["within_cap"]
        and not queue["open_claim"],
        "completed single protected worker required",
    )
    event_hashes = {
        f"{i:08d}": sha(q.STATE / "events" / f"{i:08d}.json")
        for i, e in enumerate(rows, 1)
        if e["kind"] in {"grant", "window", "acquire", "enter", "release"}
        and (e.get("job") == JOB or e.get("lane") == "protected-sac")
    }
    (window,) = [
        r for r in rows if r.get("lane") == "protected-sac" and r["kind"] == "window"
    ]
    q.require(
        window["end"] <= q.SAC_CUTOFF and window["end"] - window["start"] == 10800,
        "protected calendar",
    )
    reservation_path = q.BASE / "reservations" / (JOB + ".registered.json")
    reservation = q.read(reservation_path)
    q.require(
        sha(reservation_path) == R7
        and reservation["package_preflight_sha256"] == GREEN,
        "independently received gate identities",
    )
    root = q.WORKSPACE / reservation["checkout"]
    reg, inputs = verify_inputs(reservation, root)
    raw = (root / reservation["receipt_path"]).parent
    complete = q.read(raw / "complete.json")
    q.require(
        q.read(raw / "entry.json")["pid"] == claims[0]["worker"][0]
        and complete["seal"] == q.SAC_SEAL
        and not (raw / "stopped.json").exists(),
        "native identity and disposition",
    )
    total, cells = Counter(), {}
    effects = {k: [] for k in ("fresh", "adaptive")}
    for pair in reg["pairs"]:
        folder = raw / str(pair["seed"])
        for name in ("initial", "prefit", "warmup", "initial_diagnostics"):
            q.require(
                sha(folder / "ordinary" / (name + ".json"))
                == sha(folder / "auxiliary" / (name + ".json")),
                "paired witness " + name,
            )
        panels = {}
        for arm in ARMS:
            cell = folder / arm
            q.require(
                sha(cell / "0-diagnostic.jsonl")
                == q.read(cell / "initial_diagnostics.json")["sha256"],
                "initial physical parity",
            )
            limits = reservation["cells"][f"{pair['seed']}-{arm}"]
            published = complete["cells"][f"{pair['seed']}/{arm}"]
            local_report = q.read(cell / "report.json")
            q.require(
                all(local_report[k] == v for k, v in published.items()),
                "native cell report",
            )
            panels[arm], cells[str(pair["seed"]) + "/" + arm] = verify_cell(
                cell, pair, arm, reg, limits, total
            )
        for bank in effects:
            effects[bank].append(panels["auxiliary"][bank] - panels["ordinary"][bank])
    q.require(
        total == complete["totals"]
        and all(total[k] == v for k, v in reg["exact_totals"].items())
        and total["eval_steps"] <= reg["max_eval_steps"],
        "global reconciliation",
    )
    statistics = {
        bank: compare(
            effect,
            complete["conditional_intervals"][bank],
            reg["bootstrap_seed"],
            bank == "fresh",
        )
        for bank, effect in effects.items()
    }
    fresh = statistics["fresh"]
    screen = dict(
        mean_interception=fresh[-1]["interception"]["pp"] >= 5,
        positive_pairs=sum(e["interception"]["pp"] > 0 for e in fresh[:3]) >= 2,
        prevention=fresh[-1]["prevention"]["pp"] >= -2,
    )
    q.require(
        screen == complete["screen"] and all(screen.values()) == complete["passes"],
        "prospective screen",
    )
    return dict(
        job=JOB,
        reservation_sha256=R7,
        seal=q.SAC_SEAL,
        preflight_sha256=GREEN,
        source=q.SAC_SOURCE,
        native_receipt_sha256=sha(raw / "complete.json"),
        inputs=inputs,
        cells=cells,
        totals=total,
        statistics=statistics,
        screen=screen,
        passes=all(screen.values()),
        claim=claims[0],
        window=window,
        scheduler_event_sha256=event_hashes,
        charged_s=queue["charged_s"],
        simulated_steps_in_readback=0,
        optimizer_steps_in_readback=0,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(json.dumps(main(), indent=2, allow_nan=False))
