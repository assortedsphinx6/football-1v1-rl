"""Manufactured suffix, counter and restore ledgers, without a simulator or policy."""

import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rank_readback as rb


def make_fixture(folder):
    cfg = json.loads(Path(rb.__file__).with_name("joint-ranking.json").read_bytes())
    lo, hi = cfg["physical_ids"]["prefix"]
    # Use artificial IDs and seeds outside the scientific populations.
    lo, hi = cfg["physical_ids"]["prefix"] = [10_000, 10_128]
    cfg["rng_domains"] = dict(
        prefix_sim=[20_000, 20_128],
        continuation=[21_000, 21_004],
        bootstrap=[22_000, 22_003],
    )
    files = {
        k: (folder / k).open("w")
        for k in (
            "prefix_attempts.jsonl",
            "prefixes.jsonl",
            "suffixes.jsonl",
            "usage.jsonl",
        )
    }
    counts = defaultdict(Counter)

    def row(name, data):
        files[name].write(json.dumps(data, allow_nan=False) + "\n")

    def debit(cell, what, branch=None):
        counts[cell][what] += 1
        base = dict(cell=cell, counts={what: 1})
        if branch is not None:
            base["branch"] = branch
        row("usage.jsonl", dict(event="begin", **base))
        row("usage.jsonl", dict(event="completed", seconds=0.001, **base))

    for i in range(64):
        sid, ordinal = lo + i, i // 4
        phase, opp = rb.STRATA[i % 4]
        steps = (1 + 4 * ((i // 4) % 4)) if phase == "possession" else 31
        checksum = sha256(str(sid).encode()).hexdigest()
        state = dict(
            state=dict(steps=steps, shot=phase == "flight", outcome="ongoing"),
            prefix_sha256=checksum,
            scenario_id=sid,
            opponent=opp,
        )
        p = dict(
            sid=sid,
            phase=phase,
            opponent=opp,
            state=state,
            state_sha256=sha256(rb.canonical(state)).hexdigest(),
            commands=[[0, 0]] * steps,
            ordinal=ordinal,
            sac_subset=ordinal < 12,
            reset_options={"scenario_id": sid},
            reset_seed=20_000 + i,
        )
        p["record_sha256"] = sha256(rb.canonical(p)).hexdigest()
        row("prefixes.jsonl", p)
        row(
            "prefix_attempts.jsonl",
            dict(sid=sid, eligible=True, steps=steps, reason="selected"),
        )
        debit(opp + "-prefix", "eval_resets")
        for _ in range(steps):
            debit(opp + "-prefix", "eval_steps")
        if ordinal >= 12:
            continue
        for seed in cfg["actors"]:
            cell = opp + "-" + seed
            for k, cmd in enumerate(rb.COMMANDS):
                # Actor and greedy share exactly the same effective action and value.
                val = [2, 2, 1, 0][k]
                u = [0.3 * val, 0.0]
                for rep in range(4):
                    n = [1, 1, 2, 2][k]
                    outcome = "save" if k < 3 else "goal"
                    hard = rb.TERMINAL[outcome] * 0.5 ** (n - 1)
                    entropy = 0.1 if n == 2 else 0.0
                    z = (
                        np.random.default_rng([21_000 + rep, sid])
                        .standard_normal((160, 2))
                        .astype("<f4")
                    )
                    row(
                        "suffixes.jsonl",
                        dict(
                            sid=sid,
                            phase=phase,
                            opponent=opp,
                            state_sha256=p["state_sha256"],
                            seed=seed,
                            command=cmd,
                            submitted=u,
                            normalized=u,
                            projected=u,
                            q=[val, val + 0.1],
                            rep=rep,
                            noise_sha256=sha256(z.tobytes()).hexdigest(),
                            alpha=0.3,
                            gamma=0.5,
                            steps=n,
                            hard=hard,
                            soft=hard + entropy,
                            discounted_entropy=entropy,
                            future_logp=[-entropy / (0.5 * 0.3)] if n == 2 else [],
                            outcome=outcome,
                        ),
                    )
                    debit(
                        cell,
                        "branch_restores",
                        dict(
                            origin_cell=opp + "-prefix",
                            scenario_id=sid,
                            step=steps,
                            prefix=checksum,
                        ),
                    )
                    for _ in range(n):
                        debit(cell, "eval_steps")
    for f in files.values():
        f.close()
    keys = ["eval_resets", "eval_steps", "branch_restores", "actor_updates"]
    total = sum(counts.values(), Counter())
    allkeys = lambda c: {k: c[k] for k in keys}
    plan = dict(
        source_commit="1" * 40,
        allocations=dict(prefix=dict(start=lo, stop=hi, phase="eval")),
        inputs={
            "results/r2_wave2/joint-ranking.json": sha256(rb.canonical(cfg)).hexdigest()
        },
        cells={k: dict(limits=allkeys(v)) for k, v in counts.items()},
        limits=allkeys(total),
    )
    (folder / "branch_plan.json").write_text(json.dumps(plan))
    receipt = dict(
        per_cell={k: allkeys(v) for k, v in counts.items()},
        actual=allkeys(total),
        frozen=cfg["actors"],
        updates=0,
    )
    (folder / "complete.json").write_text(json.dumps(receipt))
    (folder.parent / "entry.json").write_text(
        json.dumps(dict(source="1" * 40, registration_sha256="7" * 64))
    )
    (folder / "shared-prefix-manifest.json").write_text(
        json.dumps(
            dict(
                source_commit="1" * 40,
                reservation_sha256="7" * 64,
                prefixes=list(rb.rows(folder / "prefixes.jsonl")),
            )
        )
    )
    return cfg


def test_manufactured_full_census(tmp_path):
    tmp_path = tmp_path / "raw"
    tmp_path.mkdir()
    cfg = make_fixture(tmp_path)
    estimate = rb.analyze(tmp_path, cfg)
    assert json.loads(json.dumps(estimate, allow_nan=False)) == estimate
    assert estimate["census"]["suffixes"] == 2304
    rates = estimate["estimates"]["equal_panel"]["all"]["comparisons"]
    assert rates["projected_duplicate"]["numerator"] == 144
    assert rates["qmin_tie"]["denominator"] == 864
    for name in ("hard", "soft"):
        assert rates[name]["concordant_given_informative"]["denominator"] == 720
        assert rates[name]["concordant_given_informative"]["ci95"] == [1.0, 1.0]
    h = estimate["estimates"]["2"]["flight"]["commands"]["hold"]
    assert h["hard"]["mean"] == -0.5 and abs(h["soft"]["mean"] + 0.4) < 1e-12
    path = tmp_path / "complete.json"
    receipt = json.loads(path.read_bytes())
    receipt["actual"]["eval_steps"] -= 1
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="global counters"):
        rb.analyze(tmp_path, cfg)
    receipt["actual"]["eval_steps"] += 1
    path.write_text(json.dumps(receipt))
    with (tmp_path / "usage.jsonl").open("a") as f:
        f.write('{"event":"begin"}\n')
    with pytest.raises(ValueError, match="unpaired counter event"):
        rb.analyze(tmp_path, cfg)
