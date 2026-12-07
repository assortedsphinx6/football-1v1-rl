"""Manufactured saved evidence only. No optimizer.step, env constructor or reset."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3
import time

import pytest
import torch

from . import resources as r
from .claims import Registry, enter_worker, leave_worker

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
D = json.loads((ROOT / r.DESIGN).read_bytes())
COUNTS = D["receipt_schema"]["counts"]


def put(root, name, value):
    data = r.canonical(value)
    target = root / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return r.Artifact(name, r.digest(data))


def pin(root, name):
    return r.Artifact(name, r.file_digest(root / name))


def make_fixture(root):
    """Return (receipt, registration, supervisor) Artifacts relative to a fresh root."""
    root = Path(root)
    domains = {k: r.digest(k.encode()) for k in D["rng_roles"]}
    latents = [
        dict(zip(r.LATENTS, [10.0, float(i), 4.0, 14.0, 9.0, 0.0])) for i in range(2)
    ]
    schedule = [
        dict(
            occurrence=i,
            stratum=i,
            opponent=("direct", "dribbling")[i],
            physical_id=i + 70,
            latent_sha256=r.digest(r.canonical(latents[i])),
        )
        for i in range(2)
    ]
    events = []
    for i, ep in enumerate(r.schedule_check(schedule, "v1", "training", domains)):
        events.append(
            dict(
                kind="reset",
                ordinal=i,
                physical_id=ep.physical_id,
                occurrence=i,
                opponent=ep.opponent,
                latent=latents[i],
                shot_key=ep.key("episode_shot"),
                policy_key=ep.key("policy_action"),
            )
        )
        events.append(dict(kind="steps", count=2 - i))
        if i == 0:
            events.append(dict(kind="terminal"))
    events.append(
        dict(kind="update", optimizer="ppo_joint_updates", updates=1, clock=1)
    )
    for i, e in enumerate(events):
        e["seq"] = i
    inp = {
        k: asdict(put(root, k + ".json", {"manufactured": k}))
        for k in ("driver", "config", "rng_manifest")
    }
    counts = dict.fromkeys(COUNTS, 0)
    counts.update(
        attempted_resets=2,
        train_steps=3,
        completed_episodes=1,
        open_training_episodes=1,
        ppo_joint_updates=1,
    )
    cell = dict(
        algorithm="ppo",
        block=0,
        condition="A",
        version="v1",
        stage="training",
        schedule=schedule,
        domains=domains,
        inputs=inp,
        limits=counts,
        exact={"train_steps": 3},
        required_outputs=["journal", "optimizers"],
        resource_limits=dict(wall_seconds=900, output_bytes=2**30),
    )
    reg = put(
        root,
        "registration.json",
        dict(
            schema="football-f1-host-registration/v1",
            status="registered",
            scope="manufactured",
            allocation="manufactured-a",
            source_commit=r.BASE,
            runtime_sha256=r.digest(b"synthetic runtime"),
            host_id="A",
            physical_ids={"training": [70, 72]},
            namespace={"training": [70, 72]},
            cells={"ppo.0.A": cell},
        ),
    )
    opt = {"state": {0: {"step": torch.tensor(1.0)}}, "param_groups": [{"params": [0]}]}
    torch.save({"ppo_joint_updates": opt}, root / "optimizers.pt")
    outs = {
        "optimizers": asdict(pin(root, "optimizers.pt")),
        "journal": asdict(put(root, "journal.json", events)),
    }
    debit = dict(
        wall_seconds=1.5,
        cpu_seconds=1.0,
        peak_rss_bytes=4096,
        output_bytes=sum((root / v["path"]).stat().st_size for v in outs.values()),
    )
    receipt = put(
        root,
        "receipt.json",
        dict(
            schema="football-final-receipt/v1",
            registration_sha256=reg.sha256,
            release_sha256=r.digest(b"synthetic owner release"),
            source_commit=r.BASE,
            runtime_sha256=r.digest(b"synthetic runtime"),
            host_id="A",
            claim_id="manufactured-only",
            cell="ppo.0.A",
            status="completed",
            inputs=inp,
            outputs=outs,
            counts=counts,
            resources=debit,
            failure=None,
        ),
    )
    return receipt, reg, supervisor(root, receipt)


def supervisor(root, receipt):
    row = r.read(receipt, root)
    return put(
        root,
        "supervisor.json",
        dict(
            receipt_sha256=receipt.sha256,
            **{
                k: row[k]
                for k in (
                    "cell",
                    "release_sha256",
                    "claim_id",
                    "host_id",
                    "registration_sha256",
                    "status",
                    "resources",
                )
            },
        ),
    )


def readback(root, monkeypatch, receipt, reg, sup):
    for var, value in [
        ("F1_CUSTODY_ROOT", str(root)),
        ("F1_SUPERVISOR_PATH", sup.path),
        ("F1_SUPERVISOR_SHA256", sup.sha256),
    ]:
        monkeypatch.setenv(var, value)
    return r.read(r.verify_receipt(receipt, reg), root)


def test_valid(tmp_path, monkeypatch):
    a, b, c = make_fixture(tmp_path)
    assert (
        readback(tmp_path, monkeypatch, a, b, c)["actual"]["open_training_episodes"]
        == 1
    )


@pytest.mark.parametrize(
    "defect",
    [
        "counts",
        "bool",
        "latent",
        "optimizer",
        "extra_reset",
        "clock",
        "partial_release",
        "window",
        "input",
        "symlink",
    ],
)
def test_semantic_and_byte_tampering(tmp_path, monkeypatch, defect):
    a, b, c = make_fixture(tmp_path)
    row = r.read(a, tmp_path)
    if defect == "counts":
        row["counts"]["train_steps"] += 1
    if defect == "bool":
        row["counts"]["ppo_joint_updates"] = True
    if defect == "window":
        row["resources"]["wall_seconds"] = 901
    if defect == "partial_release":
        row["status"] = "failed"
    if defect == "input":
        (tmp_path / "driver.json").write_text("{}")
    if defect == "symlink":
        row["outputs"]["journal"] = dict(
            path="../journal.json", sha256=row["outputs"]["journal"]["sha256"]
        )
    if defect == "optimizer":
        torch.save(
            {
                "ppo_joint_updates": {
                    "param_groups": [{"params": [0]}],
                    "state": {0: {"step": torch.tensor(9.0)}},
                }
            },
            tmp_path / "optimizers.pt",
        )
        row["outputs"]["optimizers"] = asdict(pin(tmp_path, "optimizers.pt"))
    if defect in ("latent", "extra_reset", "clock"):
        events = json.loads((tmp_path / "journal.json").read_bytes())
        if defect == "latent":
            events[0]["latent"]["start_y"] = 222.0
        if defect == "extra_reset":
            events.insert(1, events[0].copy())
        if defect == "clock":
            events[-1]["clock"] = 9
        row["outputs"]["journal"] = asdict(put(tmp_path, "journal.json", events))
    a = put(tmp_path, "receipt.json", row)
    with pytest.raises((ValueError, TypeError)):
        readback(tmp_path, monkeypatch, a, b, supervisor(tmp_path, a))


def test_failed_reset_keeps_debit(tmp_path, monkeypatch):
    a, b, c = make_fixture(tmp_path)
    row = r.read(a, tmp_path)
    first = json.loads((tmp_path / "journal.json").read_bytes())[0]
    first["kind"] = "reset_attempt_failed"
    first.pop("latent")
    journal = put(tmp_path, "stopped.json", [first])
    row.update(
        status="stopped",
        failure=dict(stage="reset", last_confirmed_event=0, error="fixture"),
        outputs={"journal": asdict(journal)},
        counts=dict(dict.fromkeys(COUNTS, 0), attempted_resets=1),
    )
    row["resources"]["output_bytes"] = (tmp_path / journal.path).stat().st_size
    a = put(tmp_path, "receipt.json", row)
    out = readback(tmp_path, monkeypatch, a, b, supervisor(tmp_path, a))
    assert (
        out["status"] == "stopped"
        and out["actual"]["train_steps"] == 0
        and not out["relaunch"]
    )


def test_paired_blocks(tmp_path):
    _, reg, _ = make_fixture(tmp_path)
    cell = r.read(reg, tmp_path)["cells"]["ppo.0.A"]
    cells = {}
    for arm in "ABCD":
        c = deepcopy(cell)
        c.update(
            host_id="A",
            version="v1" if arm in "AB" else "v2",
            initial_tensors={
                k: r.digest(k.encode()) for k in ("actor_init", "critic_init")
            },
        )
        if c["version"] == "v2":
            for i, v in enumerate(c["schedule"]):
                v["opponent"] = ("fixed_actual", "pressure_actual")[i]
        cells[arm] = c
    r.verify_pairing(cells)
    for key in ("initial", "physical", "role", "balance", "host"):
        s = deepcopy(cells)
        c = s["C"]
        if key == "initial":
            c["initial_tensors"]["actor_init"] = r.digest(b"other initialization")
        if key == "physical":
            c["schedule"][0]["latent_sha256"] = r.digest(b"changed latent")
        if key == "role":
            c["domains"]["actor_init"] = c["domains"]["critic_init"]
        if key == "balance":
            c["schedule"][1].update(stratum=0, opponent="fixed_actual")
        if key == "host":
            c["host_id"] = "B"
        with pytest.raises(ValueError):
            r.verify_pairing(s)


def test_registry_cross_device_and_crash(tmp_path):
    _, reg, _ = make_fixture(tmp_path)
    db = Registry.initialize(
        tmp_path / "registry.sqlite", r.digest(b"test only"), [(100, 110)]
    )
    db.mirror(reg, tmp_path, r7_sha256=reg.sha256)
    other = r.read(reg, tmp_path)
    other.update(allocation="other", host_id="B")
    b = put(tmp_path, "other.json", other)
    with pytest.raises(ValueError, match="overlap"):
        db.mirror(b, tmp_path, r7_sha256=b.sha256)
    review = put(
        tmp_path,
        "readiness.json",
        dict(
            schema="football-f1-resource-readback/v1",
            host_id="A",
            runtime={"sha256": other["runtime_sha256"]},
            snapshot_pass=True,
            join_blockers=[],
        ),
    )
    release = dict(
        schema="football-f1-owner-release/v1",
        owner_reference="manufactured",
        attempts=1,
        allocation="manufactured-a",
        host_id="A",
        registration_sha256=reg.sha256,
        resource_review_sha256=review.sha256,
        runtime_sha256=other["runtime_sha256"],
        start_unix=time.time() - 2,
        end_unix=time.time() + 120,
        worker_seconds=60,
    )
    with pytest.raises(ValueError):
        db.grant(
            release, owner_sha256=r.digest(b"inter-agent"), review=review, root=tmp_path
        )

    def try_grant(_):
        try:
            return db.grant(
                release,
                owner_sha256=r.digest(r.canonical(release)),
                review=review,
                root=tmp_path,
            )
        except sqlite3.IntegrityError:
            return None

    with ThreadPoolExecutor(2) as pool:
        (grant,) = [g for g in pool.map(try_grant, range(2)) if g]
    pin_ = r.digest(r.canonical(grant))
    with pytest.raises(ValueError):
        enter_worker(tmp_path, grant, host_id="B", grant_sha256=pin_)
    who = enter_worker(tmp_path, grant, host_id="A", grant_sha256=pin_)
    with pytest.raises(FileExistsError):
        enter_worker(tmp_path, grant, host_id="A", grant_sha256=pin_)
    leave_worker(tmp_path, who)
    end = put(
        tmp_path,
        "stop.json",
        dict(
            claim_id=grant["claim_id"],
            host_id="A",
            process_group_empty=True,
            registration_sha256=reg.sha256,
            release_sha256=grant["release_sha256"],
            external_wall_seconds=1.75,
            status="failed",
        ),
    )
    db.close(grant, end, tmp_path)
    assert try_grant(None) is None


def test_proposal_and_host_inventory():
    p = json.loads((HERE / "pilot-proposal.json").read_bytes())
    ex = json.loads((HERE / "exclusions.json").read_bytes())
    r.verify_proposal(p, D, ex["ranges"])
    p["hosts"]["A"]["physical"]["iid"] = p["hosts"]["B"]["physical"]["iid"]
    with pytest.raises(ValueError, match="overlap"):
        r.verify_proposal(p, D, ex["ranges"])


def make_native_fixture(root):
    """No fit: manufactured BC state_dict + Adam clock, real R7 journal encoding.

    Returns (receipt, registration, supervisor), all relative to root. This
    exercises the native reader independently of producer-fixture availability.
    """
    from .native import tensors_sha

    root = Path(root)
    cell_name = "bc.0.A"
    folder = root / "offline" / cell_name
    folder.mkdir(parents=True)
    inputs = {
        k: asdict(put(root, k + ".json", {"fixture": k}))
        for k in (
            "driver",
            "config",
            "environment_seal",
            "dataset_view",
            "execution_plan",
        )
    }
    seeds = {"actor_init": 201, "critic_init": 202, "offline_row": 203}
    inputs["rng_manifest"] = asdict(put(root, "rng.json", {"blocks": [seeds]}))
    fit = dict(
        algorithm="bc",
        block=0,
        condition="A",
        **{
            k: inputs[k]
            for k in (
                "environment_seal",
                "dataset_view",
                "execution_plan",
                "rng_manifest",
            )
        },
    )
    rng = {"bit_generator": "PCG64", "state": "fixture"}
    state = {"actor.weight": torch.zeros(2, 14)}
    opt = {"param_groups": [{"params": [0]}], "state": {0: {"step": torch.tensor(1.0)}}}
    path = folder / "checkpoint.pt"
    torch.save(
        dict(
            schema="football-final-offline-checkpoint/v1",
            method="bc",
            fit=fit,
            state=state,
            model_sha256=tensors_sha(state),
            optimizers={"actor": opt},
            row_rng=rng,
        ),
        path,
    )
    checkpoint = pin(root, path.relative_to(root).as_posix())
    report = put(
        root,
        "offline/" + cell_name + "/fit.json",
        dict(
            fit=fit,
            checkpoint=asdict(checkpoint),
            batches=1,
            rows=128,
            model_sha256=tensors_sha(state),
            initial={"actor": r.digest(b"fixture actor")},
            seeds=seeds,
            final_row_rng=rng,
            environment_calls=0,
        ),
    )
    delta = {"actor_updates": 1, "offline_rows": 128}
    counts = dict(dict.fromkeys(COUNTS, 0), **delta)
    op = dict(cell=cell_name, counts=delta)
    (root / "usage.jsonl").write_bytes(
        b"".join(
            r.canonical(e) + b"\n"
            for e in (
                dict(event="begin", **op),
                dict(event="completed", seconds=0.0, **op),
            )
        )
    )
    usage = pin(root, "usage.jsonl")
    native_outputs = {
        "checkpoint": asdict(checkpoint),
        "fit": asdict(report),
        "usage": asdict(usage),
    }
    cell = dict(
        algorithm="bc",
        condition="A",
        block=0,
        format="r7-native",
        fixture_clock_only=True,
        stage="offline",
        version="v1",
        inputs=inputs,
        schedule=[],
        domains={role: r.digest(role.encode()) for role in D["rng_roles"]},
        limits=counts,
        exact=delta,
        required_outputs=["fit", "checkpoint"],
        resource_limits={"wall_seconds": 900, "output_bytes": 2**30},
    )
    reg = put(
        root,
        "registration.json",
        dict(
            schema="football-f1-host-registration/v1",
            status="registered",
            scope="manufactured",
            allocation="native-fixture",
            source_commit=r.BASE,
            runtime_sha256=r.digest(b"runtime"),
            host_id="A",
            namespace={"reserved": [70, 72]},
            physical_ids={},
            cells={cell_name: cell},
        ),
    )
    files = {f.name: r.file_digest(f) for f in folder.iterdir()}
    resources = dict(
        wall_seconds=1.5,
        cpu_seconds=1.0,
        peak_rss_bytes=4096,
        output_bytes=sum(f.stat().st_size for f in folder.iterdir())
        + (root / "usage.jsonl").stat().st_size,
    )
    receipt = put(
        root,
        "offline/" + cell_name + "/receipt.json",
        dict(
            schema="football-final-receipt/v1",
            registration_sha256=reg.sha256,
            release_sha256=r.digest(b"manufactured release"),
            source_commit=r.BASE,
            runtime_sha256=r.digest(b"runtime"),
            host_id="A",
            claim_id="manufactured-only",
            cell=cell_name,
            status="completed",
            inputs=inputs,
            outputs=native_outputs,
            counts=counts,
            resources=resources,
            failure=None,
        ),
    )
    witness = r.read(supervisor(root, receipt), root)
    sup = put(
        root, "supervisor.json", dict(witness, usage=asdict(usage), native_files=files)
    )
    return receipt, reg, sup


def test_native_checkpoint_and_usage(tmp_path, monkeypatch):
    a, b, c = make_native_fixture(tmp_path)
    verified = readback(tmp_path, monkeypatch, a, b, c)
    assert (
        verified["actual"]["offline_rows"] == 128
        and verified["native_initial"]["actor"]
    )
    path = tmp_path / "usage.jsonl"
    path.write_bytes(path.read_bytes().splitlines(keepends=True)[0])
    with pytest.raises(ValueError, match="pin"):
        readback(tmp_path, monkeypatch, a, b, c)


def test_artifact_symlink_escape(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.write_bytes(b"authenticated bytes")
    (root / "data").symlink_to(outside)
    with pytest.raises(ValueError, match="outside root"):
        r.Artifact("data", r.file_digest(outside)).verified_path(root)


def test_pilot_schedule_and_role_separation():
    from .pilot import projection

    proposal = json.loads((HERE / "pilot-proposal.json").read_bytes())
    seen = set()
    for host in ("A", "B"):
        schedule = projection(proposal, host)
        for ids in schedule["training"].values():
            assert len(ids) == len(set(ids)) == 2049
            assert all(i % 2 == j % 2 for j, i in enumerate(ids))
            assert not seen.intersection(ids)
            seen.update(ids)
        assert len(set(schedule["domains"].values())) == 44


def test_close_requires_supervisor_proof(tmp_path):
    _, reg, _ = make_fixture(tmp_path)
    db = Registry.initialize(tmp_path / "db", r.digest(b"db"), [])
    db.mirror(reg, tmp_path, r7_sha256=reg.sha256)
    g = dict(
        claim_id="stopped",
        host_id="A",
        registration_sha256=reg.sha256,
        release_sha256=r.digest(b"ok"),
    )
    doc = dict(g, external_wall_seconds=1, process_group_empty=False, status="failed")
    with pytest.raises(ValueError, match="uncertain"):
        db.close(g, put(tmp_path, "end.json", doc), tmp_path)


def test_registry_rejects_shortened_native_pilot_plan(tmp_path):
    _, reg, _ = make_fixture(tmp_path)
    doc = r.read(reg, tmp_path)
    doc["scope"] = "f1-pilot"
    reg = put(tmp_path, "bad-issue.json", doc)
    db = Registry.initialize(tmp_path / "db", r.digest(b"db"), [])
    with pytest.raises(ValueError, match="pilot namespace"):
        db.mirror(reg, tmp_path, r7_sha256=reg.sha256)


def test_external_usage_bytes_checked_independently(tmp_path, monkeypatch):
    receipt, reg, sup = make_native_fixture(tmp_path)
    doc = r.read(sup, tmp_path)
    doc["native_files"].clear()
    with pytest.raises(ValueError, match="output inventory"):
        readback(tmp_path, monkeypatch, receipt, reg, put(tmp_path, "wrong.json", doc))


def test_whole_host_overruns_include_failed_attempts():
    from .pilot import host_overruns

    limits = D["readiness_proposal_per_host"]
    sample = dict(
        train_steps=8192,
        train_reset_attempts=8196,
        supervised_batches=32,
        offline_batches=32,
        assessment_attempts=96,
        assessment_steps=15360,
        new_bytes=2**30,
        external_wall_seconds=900.0,
    )
    assert host_overruns(sample, limits) == []
    sample.update(external_wall_seconds=901.0, train_reset_attempts=8197)
    assert host_overruns(sample, limits) == [
        "external_wall_seconds",
        "train_reset_attempts",
    ]
