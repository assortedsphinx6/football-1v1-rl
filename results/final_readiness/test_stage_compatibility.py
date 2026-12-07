"""Manufactured release and saved-byte checks only. No science worker is launched."""

from dataclasses import asdict
from datetime import datetime, timezone, timedelta
from pathlib import Path
import json
import gzip
import subprocess
import time

import pytest

from . import claims, native, resources as r
from .test_resources import make_fixture, pin, put, ROOT


def stage(root, name, parent=None):
    _, old, _ = (
        make_fixture(root)
        if not (root / "registration.json").exists()
        else (None, pin(root, "registration.json"), None)
    )
    spec = r.read(old, root)
    spec.update(
        allocation=name,
        scope="f1-production",
        worker_seconds=1800,
        output_bytes_max=2**30,
        physical_ids={"train": [70, 72]},
        namespace={"train": [70, 72], "rng": [80, 81]},
        shared_pools={},
    )
    next(iter(spec["cells"].values()))["format"] = "r7-native"
    if parent:
        spec.update(
            shared_pools={
                k: dict(role=k, registration_sha256=parent.sha256)
                for k in spec["namespace"]
            },
            namespace={},
        )
    return put(root, name + ".json", spec)


def test_shared_physical_and_rng_roles(tmp_path):
    store = claims.Registry.initialize(
        tmp_path / "db", r.digest(b"fixture"), [(200, 220)]
    )
    parent = stage(tmp_path, "collect")
    store.mirror(parent, tmp_path, r7_sha256=parent.sha256)
    child = stage(tmp_path, "fit", parent)
    child_spec = r.read(child, tmp_path)
    reads = []

    def load_parent(pin):
        reads.append(pin)
        assert pin == parent.sha256
        return r.read(parent, tmp_path)

    for _ in range(2):
        assert claims.validate_pools(child_spec, load_parent) == child_spec[
            "physical_ids"
        ] | {"rng": [80, 81]}
    assert reads == [parent.sha256, parent.sha256]

    store.mirror(child, tmp_path, r7_sha256=child.sha256)
    with store.transaction() as con:
        assert con.execute("select count(*) from spans").fetchone() == (3,)
    for defect in ("not-owner", "cross-role", "changed-span", "first-claim-overlap"):
        spec = r.read(child, tmp_path)
        spec["allocation"] = "other"
        if defect == "not-owner":
            spec["shared_pools"]["train"]["registration_sha256"] = child.sha256
        elif defect == "cross-role":
            spec["shared_pools"]["train"]["role"] = "rng"
        elif defect == "changed-span":
            spec["physical_ids"]["train"][1] += 1
        else:
            spec["namespace"]["fresh"] = [80, 83]
        bad = put(tmp_path, "bad.json", spec)
        with pytest.raises(ValueError):
            store.mirror(bad, tmp_path, r7_sha256=bad.sha256)


def test_stage_grant_stale_refresh_longer_budget_and_spent_failure(tmp_path):
    store = claims.Registry.initialize(tmp_path / "db", r.digest(b"fixture"), [])
    reg = stage(tmp_path, "fit")
    store.mirror(reg, tmp_path, r7_sha256=reg.sha256)
    rt = r.read(reg, tmp_path)["runtime_sha256"]

    def review(name, age, registration=reg.sha256):
        live = put(
            tmp_path,
            name + "-live.json",
            dict(
                measured_utc=(
                    datetime.now(timezone.utc) - timedelta(seconds=age)
                ).isoformat(),
                ac_power=True,
            ),
        )
        return put(
            tmp_path,
            name + ".json",
            dict(
                schema="football-f1-resource-readback/v1",
                registration_sha256=registration,
                host_id="A",
                registry_id=store.identity,
                plan=asdict(reg),
                runtime={"sha256": rt},
                live_runtime=asdict(live),
                host_root=str(tmp_path),
                host_binding_sha256=r.digest(b"host"),
                snapshot_pass=True,
                join_blockers=[],
            ),
        )

    orig = review("prior", 180)
    fresh = review("live", 0)
    rel = dict(
        schema="football-f1-owner-release/v1",
        owner_reference="manufactured only",
        host_id="A",
        allocation="fit",
        attempts=1,
        worker_seconds=1800,
        start_unix=time.time() - 2,
        end_unix=time.time() + 2000,
        runtime_sha256=rt,
        registration_sha256=reg.sha256,
        resource_review_sha256=orig.sha256,
        registry_id=store.identity,
        plan_sha256=reg.sha256,
        host_root=str(tmp_path),
        host_binding_sha256=r.digest(b"host"),
    )

    def grant(release, live=None):
        return store.grant(
            release,
            owner_sha256=r.digest(r.canonical(release)),
            review=orig,
            live_review=live,
            root=tmp_path,
        )

    with pytest.raises(ValueError, match="refresh"):
        grant(rel)
    with pytest.raises(ValueError, match="dispatch"):
        grant(rel, review("wrong", 0, r.digest(b"other")))
    with pytest.raises(ValueError, match="worker seconds"):
        grant(dict(rel, worker_seconds=1801), fresh)
    g = grant(rel, fresh)
    proof = dict(
        claim_id=g["claim_id"],
        host_id="A",
        registration_sha256=reg.sha256,
        release_sha256=g["release_sha256"],
        external_wall_seconds=1801,
        process_group_empty=True,
        exit_code=1,
        status="failed",
        new_bytes=128,
        overruns=["external_wall_seconds"],
        host_actual={"external_wall_seconds": 1801, "new_bytes": 128},
        errors={"fit": "manufactured stop"},
    )
    with pytest.raises(ValueError):
        store.close(
            g, put(tmp_path, "bad-end.json", dict(proof, status="completed")), tmp_path
        )
    store.close(g, put(tmp_path, "failed.json", proof), tmp_path)
    with pytest.raises(claims.sqlite3.IntegrityError):
        grant(rel, fresh)


def test_terminal_preflight_binds_prepared_and_live_runtime(tmp_path, monkeypatch):
    src = tmp_path / "source"
    src.mkdir()
    host = tmp_path / "host"
    host.mkdir()

    def git(*args):
        subprocess.run(
            [
                "git",
                "-C",
                str(src),
                "-c",
                "user.name=fixture",
                "-c",
                "user.email=fixture@invalid",
                *args,
            ],
            check=True,
            capture_output=True,
        )

    (src / "pyproject.toml").write_bytes((ROOT / "pyproject.toml").read_bytes())
    (src / "src").mkdir()
    (src / "src/driver.py").write_text("# manufactured\n")
    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "fixture")
    head = subprocess.check_output(
        ["git", "-C", src, "rev-parse", "HEAD"], text=True
    ).strip()
    live = json.loads((ROOT / "results/final_readiness/host-a.json").read_bytes())
    runtime = put(tmp_path, "inventory.json", live)
    spec = stage(tmp_path, "fit")
    s = r.read(spec, tmp_path)
    s.update(
        runtime=asdict(runtime),
        runtime_sha256=runtime.sha256,
        source_commit=head,
        source_files={"src/driver.py": r.file_digest(src / "src/driver.py")},
    )
    (tmp_path / "driver").write_bytes((src / "src/driver.py").read_bytes())
    next(iter(s["cells"].values()))["inputs"]["driver"] = asdict(
        pin(tmp_path, "driver")
    )
    ref = put(tmp_path, "f2-registration.json", s)
    monkeypatch.setenv("F1_SOURCE_CHECKOUT", str(src))
    monkeypatch.setattr(r, "_fresh_inventory", lambda *_: live)
    monkeypatch.setattr(claims, "machine_binding", lambda _: r.digest(b"fixture"))

    def check():
        return r.read(r.preflight(tmp_path, ref, r.digest(b"registry"), host), tmp_path)

    assert check()["snapshot_pass"]
    live["available_ram_bytes"] = 1
    assert not check()["snapshot_pass"]
    live["available_ram_bytes"] = 4 * 2**30
    live["runtime_hashes"]["python"] = r.digest(b"changed binary")
    assert "prepared runtime differs" in check()["resource_blockers"]
    (src / "src/driver.py").write_text("# changed\n")
    with pytest.raises(ValueError, match="checkout changes"):
        check()


def test_native_assessment_gzip_case_outcome_and_failed_tail(tmp_path):
    # R4 bdfa422, retained manufactured LL early-interception terminal.
    trace = json.loads(
        (Path(__file__).parent / "fixtures/early-interception.json").read_bytes()
    )
    reset = trace["raw_prefix"]["reset"]
    ep = reset["episode"]
    case = dict(
        stage="timing",
        actor="heuristic.greedy",
        checkpoint=0,
        version="v1",
        bank="iid",
        slot=0,
    )
    actor = put(tmp_path, "actor.json", {"fixture": True})
    env = r.digest(b"environment")
    binding = put(
        tmp_path,
        "binding.json",
        dict(
            panels={"iid": [ep["physical_id"]]},
            streams={
                "iid": dict(
                    episode_shot=ep["shot_domain"], policy_action=ep["policy_domain"]
                )
            },
            policies={"heuristic.greedy@0": actor.sha256},
            environments={"v1": env},
        ),
    )
    inputs = dict(binding=asdict(binding), actor=asdict(actor))
    cell = dict(
        cases=[case],
        schedule=[
            dict(
                physical_id=ep["physical_id"],
                opponent=ep["opponent"],
                latent_sha256=reset["scenario_sha256"],
            )
        ],
        version="v1",
        stage="assessment",
    )
    row = dict(
        case=case,
        actor_sha256=actor.sha256,
        factory_sha256=env,
        assignment_sha256=r.digest(r.canonical(ep)),
        outcome="interception",
        possession_prefix=trace["possession_prefix"],
        observed_flight=False,
        terminated=True,
        truncated=False,
        steps=1,
        sparse_return=1.0,
    )
    raw = tmp_path / "rows.jsonl"
    raw.write_bytes(r.canonical(row) + b"\n")
    zipped = tmp_path / "terminals.jsonl.gz"
    zipped.write_bytes(
        gzip.compress(
            r.canonical(
                dict(case=case, info=dict(trace["native_info"], final_terminal=trace))
            )
            + b"\n"
        )
    )
    counts = dict(completed_episodes=1, assessment_steps=1)
    outputs = dict(terminals=zipped, rows=raw)
    assert (
        native.assessment(outputs, inputs, tmp_path, cell, counts, True)[
            "verified_steps"
        ]
        == 1
    )
    for changed in (
        dict(row, outcome="goal"),
        dict(row, steps=2),
        dict(row, actor_sha256=env),
    ):
        raw.write_bytes(r.canonical(changed) + b"\n")
        with pytest.raises(ValueError):
            native.assessment(outputs, inputs, tmp_path, cell, counts, True)
    raw.write_bytes(b'{"case"')
    stop = native.assessment(outputs, inputs, tmp_path, cell, counts, False)
    assert stop["verified_encounters"] == 0 and stop["unpaired_records"] == 1
    assert stop["partial_files"] == ["rows.jsonl"]
    with pytest.raises(ValueError):
        native.assessment(outputs, inputs, tmp_path, cell, counts, True)
