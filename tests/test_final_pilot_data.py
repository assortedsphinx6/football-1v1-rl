"""Manufactured F2 pilot prep and bounded native-dose compatibility."""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from football_rl.offline_data import SCHEMA, array_hash
from football_rl.research import (
    final_data as data,
    final_offline as offline,
    final_prepare as prep,
)
from football_rl.research.final_contract import Artifact
from football_rl.research.final_join import fixture_run
from football_rl.research.protocol import digest
from test_final_data import four_views, input_ref, manufactured_plan


def manufactured_pilot_view(root, monkeypatch):
    """Use synthetic M4-shaped transitions as the only trusted source within the test."""
    root = Path(root)
    rows = []
    expected = []
    for sid in (9, 3, 7, 1, 8, 2, 6, 0, 31):
        for controller in range(4):
            size = 1 + (sid + controller) % 4
            for step in range(size):
                phase = float(step > 0)
                obs = np.full(14, sid / 32, np.float32)
                obs[12] = phase
                nxt = obs.copy()
                nxt[12] = 1.0
                done = step == size - 1
                if sid in (0, 1, 2, 3) and controller < 2:
                    expected.append(len(rows))
                rows.append(
                    dict(
                        obs=obs,
                        next_obs=nxt,
                        action=np.array([0.25, -0.5], np.float32),
                        reward=float(done),
                        terminated=done,
                        truncated=False,
                        episode=4 * sid + controller,
                        step=step,
                        scenario_id=sid,
                        behavior=controller,
                        opponent=sid % 2,
                        split=int(sid == 31),
                        outcome=2 if done else 0,
                    )
                )
    arrays = {
        k: np.array([r[k] for r in rows], dtype=dtype)
        for k, (dtype, _) in SCHEMA.items()
    }
    path = root / "manufactured-source.npz"
    np.savez(path, **arrays)
    idx = np.asarray(expected, dtype="<i8")
    selected = {k: v[idx] for k, v in arrays.items()}
    selected["source_row"] = idx
    monkeypatch.setattr(data, "PILOT_SOURCE_NPZ", digest(path.read_bytes()))
    monkeypatch.setattr(data, "PILOT_EXPANDED", array_hash(selected))
    return prep.prepare_pilot_view(path, output_root=root)


def test_pilot_inputs_train_only_in_original_row_order(tmp_path, monkeypatch):
    ref = manufactured_pilot_view(tmp_path, monkeypatch)
    for version in ("v1", "v2"):
        rows = data.pilot_prefit_rows(ref, version=version, output_root=tmp_path)
        assert (
            set(rows["scenario_id"]) == {0, 1, 2, 3} and len(set(rows["episode"])) == 8
        )
        assert np.all(rows["split"] == 0) and set(rows["behavior"]) == {0, 1}
        assert np.all(np.diff(rows["source_row"]) > 0)
    assert ref == prep.prepare_pilot_view(
        tmp_path / "manufactured-source.npz", output_root=tmp_path
    )
    with pytest.raises(ValueError, match="historical dataset bytes"):
        prep.prepare_pilot_view(tmp_path / "pilot-input/rows.npz", output_root=tmp_path)
    changed = data.read_json(tmp_path, ref)
    changed["source_version"] = "v2"
    with pytest.raises(ValueError, match="provenance"):
        data.pilot_prefit_rows(
            input_ref(tmp_path, "wrong.json", changed),
            version="v2",
            output_root=tmp_path,
        )
    (tmp_path / "pilot-input/rows.npz").write_bytes(b"x")
    with pytest.raises(ValueError, match="Custody digest"):
        data.pilot_prefit_rows(ref, version="v1", output_root=tmp_path)


@pytest.mark.parametrize(
    "method,condition", [("bc", "B"), ("bc", "D"), ("iql", "B"), ("iql", "D")]
)
def test_registered_pilot_dose_and_native_readback(
    tmp_path, monkeypatch, method, condition
):
    view = manufactured_pilot_view(tmp_path, monkeypatch)
    rng = input_ref(
        tmp_path,
        "rng.json",
        dict(
            schema="football-final-offline-rng/v1",
            blocks=[dict(actor_init=83, critic_init=91, offline_row=57)],
        ),
    )
    envs = {v: input_ref(tmp_path, v + ".json", [v]) for v in ("v1", "v2")}
    runtime = input_ref(tmp_path, "runtime.json", ["manufactured"])
    fit = prep.prepare_fit(
        method,
        0,
        condition,
        views={"B": view, "D": view},
        environments=envs,
        rng_manifest=rng,
        config=runtime,
        driver=runtime,
        runtime=runtime,
        scope="f1-pilot",
        output_root=tmp_path,
    )
    plan = data.read_json(tmp_path, fit.execution_plan)
    cell = plan["cell"]
    caps = dict(offline_rows=8 * 128, actor_updates=8)
    if method == "iql":
        caps.update(joint_critic_updates=8, value_updates=8)
    run = fixture_run(
        tmp_path / "run",
        cell,
        caps,
        inputs={fit.execution_plan.path: fit.execution_plan.sha256},
        source_commit="1" * 40,
        final_context=dict(
            host_id="fixture",
            claim_id="manufactured",
            registration_sha256="a" * 64,
            release_sha256="b" * 64,
            runtime_sha256=runtime.sha256,
        ),
    )
    run._spec["scope"] = "f1-pilot"
    with pytest.raises(ValueError, match="scope"):
        offline.fit_offline(fit, factory=None, run=run, output_root=tmp_path)
    assert not run.actual["actor_updates"]
    checkpoint = offline.fit_pilot(fit, factory=None, run=run, output_root=tmp_path)
    assert run.actual == caps
    payload = torch.load(checkpoint.verified_path(tmp_path), weights_only=True)
    report = data.read_json(
        tmp_path, data.reference(tmp_path, tmp_path / "offline" / cell / "fit.json")
    )
    assert payload["scope"] == report["scope"] == "f1-pilot"
    assert report["data_source_version"] == "v1" and report["version"] == (
        "v2" if condition == "D" else "v1"
    )
    assert (
        report["batches"] == 8
        and report["rows"] == 1024
        and report["environment_calls"] == 0
    )
    train = data.pilot_prefit_rows(
        view, version=report["version"], output_root=tmp_path
    )
    rng_native = np.random.default_rng(57)
    lengths = {
        e: np.count_nonzero(train["episode"] == e) for e in set(train["episode"])
    }
    probs = np.array([1 / (len(lengths) * lengths[e]) for e in train["episode"]])
    assert report["batch_indices_sha256"] == [
        digest(rng_native.choice(len(probs), 128, p=probs).astype("<i8").tobytes())
        for _ in range(8)
    ]
    assert all(
        {int(v["step"]) for v in opt["state"].values()} == {8}
        for opt in payload["optimizers"].values()
    )


def test_production_collection_plan_and_freeze_contract(tmp_path):
    historical, assignment, _ = manufactured_plan(tmp_path, "v2")
    meta, binding = data.read_json(tmp_path, assignment), data.read_json(
        tmp_path, historical
    )
    kwargs = dict(
        starts=Artifact(**meta["starts"]),
        rng_manifest=Artifact(**meta["rng"]),
        factory=Artifact(**meta["factory"]),
        controllers={k: Artifact(**v) for k, v in meta["controllers"].items()},
        source_commit=meta["source_commit"],
        **{k: Artifact(**binding[k]) for k in ("driver", "config", "runtime")},
        output_root=tmp_path,
    )
    plan, assigned = prep.prepare_collection("v2", **kwargs)
    assert prep.prepare_collection("v2", **kwargs) == (plan, assigned)
    assert data.read_json(tmp_path, assigned) == meta and data.read_json(
        tmp_path, plan
    )["assignment"] == asdict(assigned)
    _, _, schedule = data._assignments(tmp_path, assigned)
    assert (
        len(schedule) == 2100
        and len({e["episode"]["physical_id"] for e in schedule}) == 750
    )


def test_production_fit_binding_requires_four_frozen_views(four_views):
    root, refs = four_views
    envs = {
        version: data.reference(root, root / f"factory-{version}.json")
        for version in ("v1", "v2")
    }
    rng = input_ref(
        root,
        "production-blocks.json",
        dict(
            schema="football-final-offline-rng/v1",
            blocks=[
                dict(actor_init=10 + i, critic_init=20 + i, offline_row=30 + i)
                for i in range(3)
            ],
        ),
    )
    config = data.reference(root, root / "config.json")
    args = dict(
        views=dict(zip("ABCD", refs, strict=True)),
        environments=envs,
        rng_manifest=rng,
        config=config,
        driver=config,
        runtime=data.reference(root, root / "runtime.json"),
        output_root=root,
    )
    fit = prep.prepare_fit("iql", 2, "C", **args)
    plan = data.read_json(root, fit.execution_plan)
    assert (
        plan["scope"] == "f1-production"
        and plan["offline_batches"] == 5000
        and fit.dataset_view == refs[2]
    )
    assert fit.environment_seal == envs["v2"] and fit.block == 2
    args["views"]["B"] = refs[0]
    with pytest.raises(ValueError, match="production view"):
        prep.prepare_fit("bc", 0, "A", **args)
