"""Synthetic panels, manufactured prefixes and local registration failure cases."""

from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import runpy

import numpy as np
import pytest

from football_rl.research import benchmark as b
from football_rl.research.lifecycle import execute
from football_rl.research.prefix import reconstruct, suffix, witness
from football_rl.research.protocol import Plan, canonical, digest, file_digest
from test_research_protocol import checkout, release, spec

ROOT = Path(__file__).resolve().parents[1]
register = runpy.run_path(str(ROOT / "results/wave2_integration/register.py"))
PIN = "27527610ce9f31cf62d5ba95ccd2f526e74a1114"


def test_holds_are_disjoint():
    data = json.loads((ROOT / "results/wave2_integration/namespaces.json").read_bytes())
    occupied = []
    jobs = [h["job"] for h in data["holds"]] + ["r5-ranking"]
    for job in jobs:
        hold = register["current_hold"](job)
        for lo, hi in register["spans"](hold):
            assert not any(max(lo, a) < min(hi, z) for a, z in occupied)
            assert any(a <= lo < hi <= z for a, z in data["namespace_audit"]["ranges"])
            occupied.append((lo, hi))


def test_one_shot_registration(checkout, tmp_path):
    limits = {"fixture": {"fixture_steps": 1}}
    hold = dict(
        job="sample", physical_ids={"fixture": [29, 30]}, rng_domains={}, cap_s=10
    )
    raw = spec(checkout)
    record = dict(
        schema="football-wave2-reservation/v1",
        status="registered",
        source_commit=raw["source_commit"],
        checkout=checkout.name,
        runner="protocol.txt",
        registration="protocol.txt",
        config="protocol.txt",
        allowlist="allocation.json",
        files=raw["inputs"],
        checkpoints={},
        receipt_path="future/receipt.json",
        threads=1,
        min_ram_bytes=1,
        min_disk_bytes=1,
        policy_rng="fixed",
        shot_rng="disabled",
        cells=limits,
        pairing={"fixture": "single"},
        **hold,
    )
    target = tmp_path / "reservations"
    target.mkdir()
    issue = register["register"]
    sha = issue(record, {}, checkout, target, hold)
    assert file_digest(target / "sample.registered.json") == sha
    for key in ("sample", "overlap"):
        with pytest.raises(ValueError, match="overlaps"):
            issue(dict(record, job=key), {}, checkout, target, dict(hold, job=key))
    with pytest.raises(ValueError, match="custody"):
        issue(dict(record, checkpoints={"model": "f" * 64}), {}, checkout, target, hold)
    with pytest.raises(ValueError, match="envelope"):
        issue(dict(record, cap_s=11), {}, checkout, target, hold)
    with pytest.raises(ValueError, match="outside"):
        issue(
            dict(record, physical_ids={"fixture": [29, 31]}), {}, checkout, target, hold
        )


def test_separate_driver_prefix(checkout, tmp_path, monkeypatch):
    from football_rl.env import Scenario

    monkeypatch.setattr(
        Scenario,
        "from_id",
        classmethod(lambda cls, sid, cfg: cls(12.0, 0.0, 4.0, 16.0, 8.0, 1.0)),
    )
    raw = spec(checkout)
    for cell in raw["cells"].values():
        cell["variant"]["name"] = "baseline-v1"
        cell["limits"].update(fixture_resets=3, fixture_steps=12, branch_restores=3)
    raw["limits"].update(fixture_resets=6, fixture_steps=24, branch_restores=6)
    plan = Plan.from_dict(raw)
    auth, auth_hash = release(plan)
    args = (plan, auth, auth_hash, checkout)
    with execute(*args, tmp_path / "generation") as producer:
        env = producer.environment("a", "examples")
        seed = 100
        obs, _ = env.reset(seed=seed, options={"scenario_id": 29})
        for i, space in enumerate((env.action_space, env.observation_space), 1):
            space.seed(int(np.random.SeedSequence([seed, i]).generate_state(1)[0]))
        cmd = np.array([0.1, -0.25], dtype="<f4")
        next_obs = env.step(cmd)[0]
        trace = sha256(obs.tobytes() + cmd.tobytes() + next_obs.tobytes()).hexdigest()
        state = witness(env)
        row = dict(
            sid=29,
            phase="possession",
            opponent="direct",
            reset_seed=seed,
            reset_options={"scenario_id": 29},
            state=state,
            commands=[cmd.tolist()],
            state_sha256=digest(canonical(state)),
            trace_sha256=trace,
        )
        row["record_sha256"] = digest(canonical(row))
        assert producer.actual["fixture_steps"] == 1
    with execute(*args, tmp_path / "replay") as consumer:
        env = consumer.environment("b", "examples")
        with pytest.raises(ValueError, match="Unauthenticated"):
            reconstruct(env, row, "0" * 64)
        assert consumer.actual["fixture_resets"] == 0
        token = reconstruct(env, row, row["record_sha256"])
        context = {"calls": 0}
        rng = np.random.default_rng(94)

        def policy(obs, state, rng):
            state["calls"] += 1
            return rng.uniform(-0.5, 0.5, 2), state

        results = [
            suffix(env, token, cmd, policy, context, rng, 2)
            for cmd in ([1, 0], [-1, 0], [1, 0])
        ]
        assert results[0][0][1][0] == results[1][0][1][0]
        np.testing.assert_array_equal(results[0][0][1][1], results[2][0][1][1])
        assert results[0][1]["calls"] == 1 and context["calls"] == 0
        assert results[0][2].bit_generator.state != rng.bit_generator.state
        bad = dict(row, trace_sha256="f" * 64)
        bad.pop("record_sha256")
        bad["record_sha256"] = digest(canonical(bad))
        with pytest.raises(ValueError, match="diverged"):
            reconstruct(env, bad, bad["record_sha256"])
        assert consumer.per_cell["b"]["fixture_steps"] == 8
        assert consumer.per_cell["b"]["fixture_resets"] == 2
        assert consumer.per_cell["b"]["branch_restores"] == 3


def panel_fixture():
    p = dict(
        schema="football-final-benchmark/v1",
        populations={"train": [1], "diagnostic": [2], "iid": [3, 4], "held_out": [5]},
        environments={"v1": "a" * 64, "v2": "b" * 64},
        recipes={"original": "c" * 64, "improved": "d" * 64},
        conditions="e" * 64,
        actors={},
    )
    contract = dict(
        initialization="paired initial tensors",
        physical_pairing="same physical split",
        policy_noise="paired deterministic",
        update_budget="matched within recipe",
        data_split="same assignment rule",
        endpoint_rule="fixed final",
        assessment_rule="paired whole IDs",
    )
    seal = digest(canonical(contract))
    p["controls"] = {seal: contract}
    rows, originals = [], {}
    for algo in ("ppo", "sac", "bc", "iql"):
        for seed in (0, 1):
            combos = [("historical", "v1", "original")] + [
                ("fresh", env, rec)
                for env, rec in product(p["environments"], p["recipes"])
            ]
            for role, env, recipe in combos:
                name = "-".join([algo, str(seed), role, env, recipe])
                actor = dict(
                    seed=seed,
                    algorithm=algo,
                    role=role,
                    train_env=env,
                    recipe=recipe,
                    endpoint="final",
                    checkpoint=digest(name.encode()),
                    matched_controls=seal,
                    evaluation=dict.fromkeys(("v1", "v2"), "compatible"),
                    cost=dict.fromkeys(b.COSTS, 0),
                )
                p["actors"][name] = actor
                if role == "historical":
                    originals[algo, seed] = actor["checkpoint"]
                for version, bank in product(p["environments"], b.BANKS):
                    for sid in p["populations"][bank]:
                        rows.append(
                            dict(
                                actor=name,
                                eval_env=version,
                                bank=bank,
                                scenario_id=sid,
                                steps=1,
                                conditions=p["conditions"],
                                outcome="goal" if version == "v1" else "interception",
                            )
                        )
    p["rows_sha256"] = digest(canonical(rows))
    return p, rows, originals


def test_benchmark_contract():
    original = b.original_checkpoints(ROOT)
    assert len(original) == 12 and all(len(v) == 64 for v in original.values())
    plan, rows, originals = panel_fixture()

    def read(p, r):
        return b.read_panel(p, digest(canonical(p)), r, str.encode, originals)

    panel, costs = read(plan, rows)
    assert len(costs) == 40 and len(panel) == 240
    assert all(
        c["assessment_resets"] == c["assessment_steps"] == 6 for c in costs.values()
    )
    actors = ["ppo-" + str(i) + "-fresh-v1-original" for i in (0, 1)]
    pairs = [((name, "v1"), (name, "v2")) for name in actors]
    effect = b.paired_effect(
        panel, pairs, [3, 4], "iid", 8, resamples=8, actors=plan["actors"]
    )
    assert (
        effect["conditional_scenario_interval"] == [1, 1]
        and effect["training_seed_sd"] == 0
    )
    assert (
        b.paired_effect(
            panel, pairs[:1], [3, 4], "iid", 8, resamples=8, actors=plan["actors"]
        )["training_seed_sd"]
        is None
    )
    assert b.rates(b.OUTCOMES)["active_defense"] == 2 / 6
    assert b.rates(b.OUTCOMES)["prevention"] == 4 / 6
    for bad in [rows[:-1], rows + rows[:1], [dict(rows[0], outcome="save")] + rows[1:]]:
        with pytest.raises(ValueError):
            read(plan, bad)
    for mutate in [
        lambda p: p["populations"]["train"].append(3),
        lambda p: p["actors"].pop(actors[0]),
        lambda p: p["actors"][actors[0]].update(checkpoint="0" * 64),
        lambda p: p["actors"][actors[0]].update(matched_controls="1" * 64),
    ]:
        changed = deepcopy(plan)
        mutate(changed)
        with pytest.raises(ValueError):
            read(changed, rows)


@pytest.mark.parametrize(
    "phase,opponent", [("flight", "dribbling"), ("possession", "direct")]
)
def test_pinned_r2_producer_record(checkout, tmp_path, monkeypatch, phase, opponent):
    """Feed native producer bytes, including flight commands, to the independent reader."""
    import importlib.util
    import sys
    from football_rl.env import Scenario
    from football_rl.research.evidence import blob

    producer_pin = "a109dde447affe57011562c3dc05c3c6fe88ed00"
    monkeypatch.setattr(sys, "path", sys.path.copy())
    for name in ("policies", "ranking"):
        path = tmp_path / (name + ".py")
        path.write_bytes(blob(ROOT, producer_pin, "results/r2_wave2/" + name + ".py"))
        module_spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(module_spec)
        monkeypatch.setitem(sys.modules, name, module)
        module_spec.loader.exec_module(module)
    native = sys.modules["ranking"]
    monkeypatch.setattr(
        Scenario,
        "from_id",
        classmethod(lambda cls, sid, cfg: cls(12.0, 0.0, 4.0, 16.0, 8.0, 1.0)),
    )
    raw = spec(checkout)
    for c in raw["cells"].values():
        c["variant"].update(name="baseline-v1", opponent=opponent)
        c["limits"].update(fixture_steps=160, fixture_resets=1, branch_restores=1)
    raw["limits"].update(fixture_steps=320, fixture_resets=2, branch_restores=2)
    plan = Plan.from_dict(raw)
    auth, sig = release(plan)
    with execute(plan, auth, sig, checkout, tmp_path / "producer") as generation:
        live = generation.environment("a", "examples")
        _, obs, record = native.prefix(live, 29, 0, 100, phase)
        record["record_sha256"] = digest(canonical(record))
    with execute(plan, auth, sig, checkout, tmp_path / "consumer") as replay:
        dest = replay.environment("b", "examples")
        token = reconstruct(
            dest, json.loads(canonical(record)), record["record_sha256"]
        )
        restored, _ = dest.restore(token)
        np.testing.assert_array_equal(obs, restored)
        assert (
            generation.actual["fixture_steps"]
            == replay.actual["fixture_steps"]
            == len(record["commands"])
        )
        assert (
            generation.actual["fixture_resets"] == replay.actual["fixture_resets"] == 1
        )


def test_dependent_replay_requires_native_completion(tmp_path):
    root = tmp_path / "consumer"
    root.mkdir()
    registry = tmp_path / "reservations"
    registry.mkdir()
    producer = tmp_path / "producer"
    raw = producer / "run/raw"
    raw.mkdir(parents=True)
    parent = dict(
        checkout="producer",
        receipt_path="run/receipt.json",
        source_commit="a" * 40,
        physical_ids={"prefix": [100, 228]},
    )
    parent_path = registry / "joint-ranking.registered.json"
    parent_path.write_bytes(canonical(parent))
    rows = []
    for i in range(64):
        row = {"sid": 100 + i, "state": {"fixture": i}}
        row["state_sha256"] = digest(canonical(row["state"]))
        row["record_sha256"] = digest(canonical(row))
        rows.append(row)
    manifest = dict(
        source_commit=parent["source_commit"],
        reservation_sha256=file_digest(parent_path),
        prefixes=rows,
    )
    native = raw / "shared-prefix-manifest.json"
    native.write_bytes(canonical(manifest))
    native_sha = file_digest(native)
    receipt = producer / "run/receipt.json"
    receipt.write_bytes(
        canonical(
            dict(
                job="joint-ranking",
                files={"raw/shared-prefix-manifest.json": native_sha},
            )
        )
    )
    binding = dict(
        manifest="private-prefixes",
        manifest_sha256=native_sha,
        producer_receipt_sha256=file_digest(receipt),
        reservation_sha256=file_digest(parent_path),
        physical_ids=[100, 228],
    )
    record = dict(
        prefix_replay=binding,
        files={},
        checkpoints={"private-prefixes": native_sha},
        physical_ids={},
    )
    verify = register["verify_replay"]
    verify(record, root, registry, "joint-ranking")
    (producer / "run/failure.json").write_text("{}")
    with pytest.raises(ValueError, match="completed"):
        verify(record, root, registry, "joint-ranking")
