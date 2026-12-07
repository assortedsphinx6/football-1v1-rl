"""Reconcile the sealed native receipt using only saved logs and PyTorch state dicts."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REGISTER = HERE.parent / "registration.json"
SEAL = "16e87e03db5c3d819a83f275432ee41cf9a1948bc70310084361de918ff83128"
METRICS = ("interception", "prevention", "active_defense")
OUTCOMES = ("interception", "save", "miss", "goal")


def require(test, message):
    if not test:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def tensor_digest(state):
    h = sha256()
    for v in state.values():
        require(torch.isfinite(v).all(), "nonfinite tensor")
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def counts(ledger):
    scores = Counter(r[2] for r in ledger)
    return dict(zip(OUTCOMES, (scores[k] for k in OUTCOMES)))


def indicators(ledger):
    return np.array(
        [
            [
                int(o == "interception"),
                int(o != "goal"),
                int(o in ("save", "interception")),
            ]
            for _, _, o, *_ in ledger
        ],
        dtype=float,
    )


def expected_indices(rng, h, n):
    for start in range(0, n, 256):
        batch = rng.integers(5194, size=(min(n - start, 256), 128), dtype=np.int64)
        h.update(batch.astype("<i8", copy=False).tobytes())
    return h.hexdigest()


def comparison(pairs, bank, seed):
    x = np.array(pairs)
    n = x.shape[1]
    rng = np.random.default_rng(seed)
    # Same physical draws as the registered estimator, evaluated as integer multiplicities.
    if bank == "fresh":
        samples = np.column_stack(
            [rng.choice(np.arange(k, n, 2), (20000, n // 2)) for k in (0, 1)]
        )
    else:
        samples = rng.integers(n, size=(20000, n))
    multiplicities = np.zeros((20000, n), dtype=int)
    np.add.at(multiplicities, (np.arange(20000)[:, None], samples), 1)
    summaries = []
    for d in [*x, x.mean(axis=0)]:
        lo, hi = np.percentile((multiplicities @ d) * (100 / n), [2.5, 97.5], axis=0)
        summaries.append(
            {
                m: dict(
                    effect_pp=float(100 * d[:, j].mean()),
                    ci95=[float(lo[j]), float(hi[j])],
                )
                for j, m in enumerate(METRICS)
            }
        )
    return summaries


def cell(folder, pair, arm, reg):
    report = read(folder / "report.json")
    n_train = 102400
    train = rows(folder / "training.jsonl")
    trng = np.random.default_rng(pair["reset"])
    segments = Counter()
    contacts = {}
    online_only = Counter()
    warmup = Counter()
    crossing = Counter()
    previous = 0
    for end, sid, n, o in train:
        require(sid == trng.integers(*reg["banks"]["train"]), "training reset stream")
        require(
            end == previous + n and 1 <= n <= 160 and o in OUTCOMES,
            "training chronology",
        )
        segments[o] += 1
        if previous >= 512:
            online_only[o] += 1
        elif end <= 512:
            warmup[o] += 1
        else:
            crossing[o] += 1
        if o == "interception":
            contacts[end] = sid
        previous = end
    require(
        0 <= n_train - previous < 160
        and dict(segments) == report["training_outcomes"]
        and next(iter(contacts), None) == report["first_training_interception"],
        "completed training ledger",
    )
    initial = None
    rng = np.random.default_rng(pair["aux"])
    index_hash = sha256()
    previous_updates = 0
    lost_once = set()
    diagnostics = []
    updates = []
    evals = {}
    for step in reg["steps"]:
        checkpoint = read(folder / f"checkpoint-{step}.json")
        m = checkpoint["monitor"]
        n = max(step - 512, 0)
        require(
            checkpoint["step"] == m["replay_transitions"] == step
            and m["native_updates"] == n
            and checkpoint["updates"]
            == m["optimizer_steps"]
            == dict.fromkeys(("actor", "critic", "alpha"), n)
            and m["replay_row_draws"] == 64 * n
            and m["freeze_updates"] == 0,
            "native checkpoint use",
        )
        state = checkpoint["evaluation_state"]
        require(
            state["replay_pos"] == step % 100000
            and state["replay_full"] == (step >= 100000),
            "replay ring",
        )
        actor_file = folder / f"actor-{step}.pt"
        actor = torch.load(actor_file, map_location="cpu", weights_only=True)
        require(
            checkpoint["actor_sha"] == sha(actor_file)
            and tensor_digest(actor)
            == checkpoint["actor_tensor_sha"]
            == m["actor_sha256"],
            "actor snapshot",
        )
        aux = m["auxiliary"]
        treated = arm == "auxiliary"
        require(
            aux["batches"] == int(treated) * n
            and aux["row_draws"] == int(treated) * 128 * n,
            "imitation draws",
        )
        if treated:
            require(
                aux["row_index_sha256"]
                == expected_indices(rng, index_hash, n - previous_updates),
                "demonstration row identities",
            )
        previous_updates = n
        exp = m["interception_exposures"]
        require(
            {r["transition"]: r["scenario_id"] for r in exp}
            == {t: sid for t, sid in contacts.items() if t <= step},
            "replay terminal identities",
        )
        for r in exp:
            if r["samples"]:
                require(
                    max(513, r["transition"])
                    <= r["first_sample_step"]
                    <= r["last_sample_step"]
                    <= min(step, r["transition"] + 99999),
                    "terminal residence",
                )
        grad = m["gradient_l2"]
        require(
            all(g["count"] == n // m["gradient_period"] for g in grad.values()),
            "gradient monitoring cadence",
        )
        updates.append(
            dict(
                step=step,
                temperature=checkpoint["alpha"],
                native=snapshot_counts(m),
                auxiliary=aux,
                grad_l2=grad,
                interceptions=len(exp),
                sampled_terminals=sum(r["samples"] > 0 for r in exp),
                sampled_occurrences=sum(r["samples"] for r in exp),
                actor_sha256=sha(actor_file),
                eval_isolation_state=state,
            )
        )
        for bank in (
            ("diagnostic", "fresh", "adaptive") if step == n_train else ("diagnostic",)
        ):
            ledger = rows(folder / f"{step}-{bank}.jsonl")
            require(
                [r[0] for r in ledger] == list(range(*reg["banks"][bank]))
                and all(
                    len(r) == 6
                    and r[2] in OUTCOMES
                    and 1 <= r[1] <= 160
                    and np.isfinite(r[3:]).all()
                    and 0 <= r[5] <= r[3] + 1e-8
                    for r in ledger
                ),
                "evaluation assignment",
            )
            c = counts(ledger)
            duration, travel, wall = np.asarray([r[3:] for r in ledger]).sum(axis=0)
            info = dict(
                step=step,
                bank=bank,
                encounters=len(ledger),
                steps=sum(r[1] for r in ledger),
                counts=c,
                rates_pct={
                    m: float(p)
                    for m, p in zip(METRICS, 100 * indicators(ledger).mean(axis=0))
                },
                closing_m_s=float(travel / duration) if duration else None,
                wall_fraction=float(wall / duration) if duration else None,
            )
            if bank == "diagnostic":
                successes = {r[0] for r in ledger if r[2] == "interception"}
                if initial is None:
                    initial = successes
                info.update(
                    initial=len(initial),
                    retained=len(initial & successes),
                    lost=len(initial - successes),
                    outside_initial=len(successes - initial),
                    retained_after_intermediate_loss=len(lost_once & successes),
                )
                reported = report["retention"][reg["steps"].index(step)]
                require(
                    reported["retained"] == info["retained"]
                    and reported["new_vs_initial"] == info["outside_initial"],
                    "retention identity",
                )
                lost_once |= initial - successes
            diagnostics.append(info)
            if bank != "diagnostic":
                evals[bank] = indicators(ledger)
    end_file = folder / "final.pt"
    require(
        sha(end_file) == read(folder / "final_hash.json")["sha256"], "endpoint archive"
    )
    end = torch.load(end_file, map_location="cpu", weights_only=True)
    require(
        end["online_steps"] == n_train and end["native_updates"] == n,
        "endpoint counters",
    )
    require(
        all(torch.equal(end["policy"]["actor." + k], v) for k, v in actor.items()),
        "final actor and native policy",
    )
    require(
        tensor_digest(dict(end["policy"], log_alpha=end["log_alpha"]))
        == state["learner"],
        "final learner, targets and temperature identity",
    )
    for opt in ("actor_adam", "critic_adam", "alpha_adam"):
        require(
            {int(v["step"]) for v in end[opt]["state"].values()} == {n},
            "serialized Adam counter",
        )
    require(
        np.isclose(float(end["log_alpha"].exp()), checkpoint["alpha"]),
        "serialized temperature",
    )
    return (
        dict(
            arm=arm,
            seed=pair["seed"],
            training_ledger=dict(
                episodes=len(train),
                steps=previous,
                unfinished_steps=n_train - previous,
                outcomes=dict(segments),
                wholly_stochastic_online=dict(online_only),
                wholly_uniform_warmup=dict(warmup),
                crossing_warmup_boundary=dict(crossing),
                first_interception=next(iter(contacts), None),
            ),
            checkpoints=updates,
            assessments=diagnostics,
            supervision=report["supervision"],
            online_s=report["online_seconds"],
            eval_s=report["eval_seconds"],
            final_sha256=sha(end_file),
        ),
        evals,
    )


def snapshot_counts(m):
    return dict(
        adam=m["optimizer_steps"],
        replay_draws=m["replay_row_draws"],
        training_steps=m["replay_transitions"],
    )


def reconcile(root):
    custody = read(HERE / "custody.json")
    members = {
        str(p.relative_to(root)): dict(bytes=p.stat().st_size, sha256=sha(p))
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }
    require(
        members == custody["members"]
        and custody["r6_status"] == "finished"
        and custody["r6_exit_code"] == 0,
        "closed archive custody",
    )
    require(
        read(root / "entry.json")["pid"] == custody["worker_pid"], "worker identity"
    )
    reg = read(REGISTER)
    require(
        sha(REGISTER) == SEAL and read(root / "entry.json")["seal"] == SEAL,
        "native registration",
    )
    rc = read(root / "complete.json")
    require(
        rc["seal"] == SEAL and not (root / "stopped.json").exists(),
        "complete native namespace",
    )
    cells = []
    paired = {b: [] for b in ("fresh", "adaptive")}
    pairing = []
    for pair in reg["pairs"]:
        d = root / str(pair["seed"])
        witnesses = {}
        for k in ("initial", "prefit", "warmup", "initial_diagnostics"):
            a, b = (read(d / arm / (k + ".json")) for arm in ("ordinary", "auxiliary"))
            require(a == b, "initialization and warmup pairing")
            witnesses[k] = a
        require(
            witnesses["initial_diagnostics"]["sha256"]
            == sha(d / "ordinary" / "0-diagnostic.jsonl")
            == sha(d / "auxiliary" / "0-diagnostic.jsonl"),
            "matched deployment",
        )
        pairing.append(dict(seed=pair["seed"], witnesses=witnesses))
        summaries = []
        for arm in ("ordinary", "auxiliary"):
            c, e = cell(d / arm, pair, arm, reg)
            cells.append(c)
            summaries.append(e)
            require(
                c["supervision"]["updates"] == 2000
                and c["supervision"]["rows_drawn"] == 256000,
                "prefit exposure",
            )
        for bank in paired:
            paired[bank].append(summaries[1][bank] - summaries[0][bank])
    effects = {b: comparison(v, b, reg["bootstrap_seed"]) for b, v in paired.items()}
    for b, panels in effects.items():
        for a, c in zip(panels, rc["conditional_intervals"][b], strict=True):
            for m in METRICS:
                np.testing.assert_allclose(
                    [a[m]["effect_pp"], *a[m]["ci95"]],
                    [c[m]["effect_pp"], *c[m]["ci95"]],
                    atol=2e-10,
                    rtol=0,
                )
    fresh = effects["fresh"]
    screen = dict(
        mean_interception=fresh[-1]["interception"]["effect_pp"] >= 5,
        positive_pairs=sum(d["interception"]["effect_pp"] > 0 for d in fresh[:3]) >= 2,
        prevention=fresh[-1]["prevention"]["effect_pp"] >= -2,
    )
    require(screen == rc["screen"] and all(screen.values()) == rc["passes"], "screen")
    agg = Counter()
    for c in cells:
        endpoint = c["checkpoints"][-1]
        agg.update(
            prefit_batches=c["supervision"]["updates"],
            prefit_draws=c["supervision"]["rows_drawn"],
            online_steps=endpoint["native"]["training_steps"],
            replay_draws=endpoint["native"]["replay_draws"],
            aux_batches=endpoint["auxiliary"]["batches"],
            aux_draws=endpoint["auxiliary"]["row_draws"],
            eval_encounters=sum(r["encounters"] for r in c["assessments"]),
            eval_steps=sum(r["steps"] for r in c["assessments"]),
            **endpoint["native"]["adam"],
        )
    require(
        dict(agg) == rc["totals"]
        and all(agg[k] == v for k, v in reg["exact_totals"].items())
        and agg["eval_steps"] <= 595200
        and agg["online_steps"] + agg["eval_steps"] <= 1209600,
        "total accounting",
    )
    return dict(
        native_receipt_sha256=sha(root / "complete.json"),
        screen=screen,
        passes=all(screen.values()),
        totals=dict(agg),
        effects=effects,
        cells=cells,
        pairing=pairing,
    )


if __name__ == "__main__":
    print(json.dumps(reconcile(Path(sys.argv[1])), indent=2, allow_nan=False))
