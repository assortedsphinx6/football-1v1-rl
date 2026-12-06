"""Synthetic registration, failure custody, common streams and offline readback."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import subprocess

import pytest

from football_rl.research.lifecycle import authorize, claim, execute, readback
from football_rl.research.protocol import COUNTERS, Plan, canonical, digest, file_digest
from football_rl.research.variants import Variant


@pytest.fixture
def checkout(tmp_path):
    path = tmp_path / "source"
    path.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=path, check=True)
    (path / "protocol.txt").write_text("Manufactured accounting fixture only.\n")
    (path / "allocation.json").write_bytes(
        canonical(
            {
                "excluded": [[50, 60]],
                "coverage": "Local unit fixture",
                "private_unknowns": "No external allocation",
            }
        )
    )
    subprocess.run(["git", "add", "."], cwd=path, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-qm",
            "Fixture inputs",
        ],
        cwd=path,
        check=True,
    )
    return path


def spec(checkout):
    cell_limits = dict.fromkeys(COUNTERS, 0)
    cell_limits.update(fixture_steps=1, fixture_resets=1)
    cell = {
        "variant": asdict(Variant("shot-v1")),
        "allocations": ["examples"],
        "streams": ["paired"],
        "limits": cell_limits,
    }
    return dict(
        schema="football-research/v1",
        study="r7-fixture",
        kind="fixture",
        source_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=checkout, text=True
        ).strip(),
        inputs={
            name: file_digest(checkout / name)
            for name in ("protocol.txt", "allocation.json")
        },
        protocol="protocol.txt",
        allocations={"examples": dict(start=29, stop=30, phase="fixture")},
        cells={"a": cell, "b": cell},
        streams={"paired": 100},
        limits={k: 2 * v for k, v in cell_limits.items()},
        wall_seconds=60,
        min_free_bytes=0,
    )


def release(plan):
    data = dict(
        schema="football-release/v1",
        study=plan.spec["study"],
        plan_sha256=plan.seal,
        allocation_review="allocation.json",
        owner_reference="test harness fixture authority",
    )
    return data, digest(canonical(data))


def test_seal_seeds_and_pairing(checkout):
    raw = spec(checkout)
    plan = Plan.from_dict(raw)
    raw["study"] = "other"
    assert plan.spec["study"] == "r7-fixture" and plan.seal != Plan.from_dict(raw).seal
    assert plan.rng("a", "paired", 0).random() == plan.rng("b", "paired", 0).random()
    assert plan.rng("a", "paired", 1).random() != plan.rng("a", "paired", 0).random()
    with pytest.raises(ValueError):
        authorize(Plan.from_dict(raw), *release(plan))


@pytest.mark.parametrize(
    "lo,hi",
    [
        (940000000, 940000001),
        (1990300500, 1990300501),
        (2000306102, 2000306103),
        (1950100000, 1950100001),
        (930000000, 930000002),
        (100, 101),
        (5, 5),
        (False, 1),
    ],
)
def test_reserved_ranges(checkout, lo, hi):
    raw = spec(checkout)
    raw["allocations"]["examples"].update(start=lo, stop=hi)
    with pytest.raises(ValueError):
        Plan.from_dict(raw)


def test_scientific_composition_rejected(checkout):
    raw = spec(checkout)
    raw["kind"] = "study"
    raw["allocations"]["examples"]["phase"] = "train"
    raw["cells"]["a"]["variant"]["name"] = "composition-fixture-v1"
    with pytest.raises(ValueError, match="fixture-only"):
        Plan.from_dict(raw)


def test_lifecycle_and_tampering(checkout, tmp_path, monkeypatch):
    from football_rl.env import Scenario

    monkeypatch.setattr(
        Scenario,
        "from_id",
        classmethod(lambda cls, sid, cfg: cls(12.0, 0.0, 4.0, 16.0, 8.0, 1.0)),
    )
    plan = Plan.from_dict(spec(checkout))
    auth, auth_hash = release(plan)
    root = tmp_path / "artifacts"
    with execute(plan, auth, auth_hash, checkout, root) as run:
        env = run.environment("a", "examples")
        with pytest.raises(ValueError):
            env.reset(options={"scenario_id": 30})
        env.reset(options={"scenario_id": 29})
        with pytest.raises(ValueError, match="budget"):
            env.restore(env.snapshot())
        env.step([0.0, 0.0])
        with pytest.raises(ValueError, match="budget"):
            env.step([0.0, 0.0])
        (run.outputs / "fixture.json").write_bytes(canonical({"synthetic": True}))
    receipt_sha = file_digest(run.folder / "complete.json")
    result = readback(run.folder, receipt_sha, auth_hash)
    assert result["actual"]["fixture_steps"] == result["actual"]["fixture_resets"] == 1
    assert result["actual"]["train_steps"] == result["actual"]["eval_steps"] == 0
    with pytest.raises(RuntimeError, match="Closed"):
        env.step([0.0, 0.0])
    with pytest.raises(FileExistsError):
        with execute(plan, auth, auth_hash, checkout, root):
            pytest.fail("Duplicate execution")
    (run.outputs / "fixture.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Artifact"):
        readback(run.folder, receipt_sha, auth_hash)


def test_failed_work_retains_pending_debit(checkout, tmp_path):
    plan = Plan.from_dict(spec(checkout))
    with pytest.raises(RuntimeError):
        with execute(plan, *release(plan), checkout, tmp_path / "runs") as run:
            with run.debit("b", fixture_steps=1):
                raise RuntimeError("fixture interrupt")
    failure = json.loads((run.folder / "failure.json").read_bytes())
    assert failure["pending"] == {"cell": "b", "counts": {"fixture_steps": 1}}
    assert failure["actual"]["fixture_steps"] == 0
    assert not (run.folder / "complete.json").exists()


def test_provenance_checked_before_claim(checkout, tmp_path):
    plan = Plan.from_dict(spec(checkout))
    raw = plan.spec
    raw["inputs"]["protocol.txt"] = "0" * 64
    wrong = Plan.from_dict(raw)
    root = tmp_path / "runs"
    with pytest.raises(ValueError, match="Input digest"):
        with execute(wrong, *release(wrong), checkout, root):
            pytest.fail("Unverified input")
    assert not root.exists()
    with pytest.raises(ValueError):
        with execute(plan, release(plan)[0], "0" * 64, checkout, root):
            pytest.fail("Unverified authorization")


def test_simultaneous_collision_claims(checkout, tmp_path):
    raw = spec(checkout)
    first = Plan.from_dict(raw)
    raw["study"] = "other"
    second = Plan.from_dict(raw)
    review = json.loads((checkout / "allocation.json").read_bytes())
    with pytest.raises(ValueError, match="reviewed"):
        claim(tmp_path, first, dict(review, excluded=[[29, 30]]))
    with ThreadPoolExecutor(2) as executor:
        jobs = [executor.submit(claim, tmp_path, p, review) for p in (first, second)]
        failures = [job.exception() for job in jobs]
    assert sum(e is None for e in failures) == 1
    assert any(isinstance(e, ValueError) and "Collision" in str(e) for e in failures)


def test_evidence_index_authenticates_git_bytes(checkout, tmp_path):
    from football_rl.research.evidence import verify_index

    pin = spec(checkout)["source_commit"]
    row = dict(
        study="sample",
        status="fixture",
        source=pin,
        checkout=pin,
        files={"protocol.txt": file_digest(checkout / "protocol.txt")},
    )
    index = tmp_path / "index.json"
    index.write_bytes(canonical([row]))
    assert verify_index(index, checkout)[0]["verified_hashes"] == 1
    row["files"]["protocol.txt"] = "0" * 64
    index.write_bytes(canonical([row]))
    with pytest.raises(ValueError, match="differs"):
        verify_index(index, checkout)


def test_portable_inventory_matches_independent_r6_receipt():
    from football_rl.research.evidence import offline_inventory

    ref = "2832fedd0d463de0966d6128214d4d3b21806593"
    if subprocess.run(["git", "cat-file", "-e", ref], capture_output=True).returncode:
        pytest.skip(f"Full history required for portable inventory parity: {ref}")
    receipt = json.loads(
        subprocess.check_output(
            ["git", "show", ref + ":results/r6_compute/r5_release_readback.json"]
        )
    )
    assert offline_inventory() == json.loads(receipt["cli"][-1])


def test_scientific_scalars_and_exclusive_publication(tmp_path, monkeypatch):
    import numpy as np
    import football_rl.research.lifecycle as lifecycle

    receipt = tmp_path / "complete.json"
    data = {"pass": np.bool_(False), "n": np.int64(3), "value": np.float32(0.5)}
    for invalid in [np.nan, np.float32(np.inf), -float("inf"), np.array([1])]:
        with pytest.raises((ValueError, TypeError)):
            lifecycle.write_new(receipt, {"invalid": invalid})
        assert not receipt.exists()
    with monkeypatch.context() as m:

        def interrupted(*args):
            raise KeyboardInterrupt

        m.setattr(lifecycle.os, "link", interrupted)
        with pytest.raises(KeyboardInterrupt):
            lifecycle.write_new(receipt, data)
        assert not receipt.exists()
    lifecycle.write_new(receipt, data)
    with pytest.raises(FileExistsError):
        lifecycle.write_new(receipt, {})
    assert json.loads(receipt.read_bytes()) == {"pass": False, "n": 3, "value": 0.5}


def test_preflight_and_failed_initialization(checkout, tmp_path, monkeypatch):
    import football_rl.research.lifecycle as lifecycle

    plan = Plan.from_dict(spec(checkout))

    def attempt(root):
        with execute(plan, *release(plan), checkout, root):
            pytest.fail("Unexpected launch")

    with pytest.raises(ValueError, match="parent"):
        attempt(tmp_path / "absent" / "artifacts")
    root = tmp_path / "runs"
    with monkeypatch.context() as m:
        from types import SimpleNamespace

        m.setattr(lifecycle.shutil, "disk_usage", lambda p: SimpleNamespace(free=-1))
        with pytest.raises(OSError, match="disk"):
            attempt(root)
    assert not root.exists()
    with monkeypatch.context() as m:

        def stop(*args):
            raise OSError("fixture storage fault")

        m.setattr(lifecycle.Execution, "__init__", stop)
        with pytest.raises(OSError, match="storage"):
            attempt(root)
    folder = root / plan.spec["study"]
    failure = json.loads((folder / "failure.json").read_bytes())
    assert (
        failure["stage"] == "initialization"
        and failure["message"] == "fixture storage fault"
    )
    assert not (folder / "complete.json").exists()
    with pytest.raises(FileExistsError):
        attempt(root)


def test_accounted_same_state_replay(checkout, tmp_path, monkeypatch):
    from dataclasses import replace
    import numpy as np
    from football_rl.env import Scenario
    from football_rl.research.lifecycle import Snapshot

    monkeypatch.setattr(
        Scenario,
        "from_id",
        classmethod(lambda cls, sid, cfg: cls(7.0, 0.0, 5.0, 20.0, 8.0, 1.2)),
    )
    raw = spec(checkout)
    import copy

    raw["cells"]["b"] = copy.deepcopy(raw["cells"]["a"])
    for cell in raw["cells"].values():
        cell["limits"].update(fixture_steps=400, branch_restores=4)
        cell["variant"] = asdict(Variant("composition-fixture-v1", "adaptive", 4, "A4"))
    raw["limits"] = {k: 2 * n for k, n in raw["cells"]["a"]["limits"].items()}
    plan = Plan.from_dict(raw)
    with execute(plan, *release(plan), checkout, tmp_path / "runs") as run:
        a, b = (run.environment(cell, "examples") for cell in ("a", "b"))
        with pytest.raises(ValueError):
            a.snapshot()
        with pytest.raises(ValueError):
            b.restore(Snapshot())
        a.reset(seed=17, options={"scenario_id": 29})
        a.env.state = replace(
            a.env.state, keeper=np.array([14.0, 0.0]), keeper_v=np.array([-1.5, 0.0])
        )
        a.step([0.0, 0.0])
        assert a.env.feint.mode == "bait"
        # Manufactured wall-clamped keeper while retaining the live steering memory.
        a.env.state = replace(
            a.env.state, keeper=np.array([23.0, 12.0]), keeper_v=np.array([0.0, 2.0])
        )
        bait = a.snapshot()
        original_variant = b.env.variant
        b.env.variant = Variant()
        with pytest.raises(ValueError, match="Incompatible"):
            b.restore(bait)
        b.env.variant = original_variant
        b.restore(bait)
        assert not np.shares_memory(a.env.state.ball, b.env.state.ball)
        assert a.env.feint is not b.env.feint
        assert a.env.np_random.random() == b.env.np_random.random()
        np.testing.assert_array_equal(a.action_space.sample(), b.action_space.sample())
        np.testing.assert_array_equal(
            a.observation_space.sample(), b.observation_space.sample()
        )
        while True:
            was_shot = a.env.state.shot
            action = [0.0, 1.0]
            x, y = a.step(action), b.step(action)
            np.testing.assert_array_equal(x[0], y[0])
            assert x[1:] == y[1:]
            assert a.possession_prefix.hexdigest() == b.possession_prefix.hexdigest()
            assert a.env.state.keeper[1] == 12.0
            if not was_shot and a.env.state.shot:
                flight = a.snapshot()
                b.restore(flight)
                assert a.env.release == b.env.release
            if x[2] or x[3]:
                break
        assert a.env.terminal_record(x[-1]) == b.env.terminal_record(y[-1])
        obs, info = b.restore(a.snapshot())
        np.testing.assert_array_equal(obs, x[0])
        assert info == x[-1]
        assert (
            run.per_cell["b"]["branch_restores"] == 3
            and run.per_cell["b"]["fixture_resets"] == 0
        )
    result = readback(
        run.folder, file_digest(run.folder / "complete.json"), release(plan)[1]
    )
    assert result["actual"]["branch_restores"] == 3


def test_interrupted_partial_write_is_invisible(tmp_path, monkeypatch):
    import football_rl.research.lifecycle as life
    from contextlib import contextmanager

    make_temp = life.NamedTemporaryFile

    @contextmanager
    def partial(**kwargs):
        with make_temp(**kwargs) as f:

            class InterruptedFile:
                name = f.name

                def write(self, payload):
                    f.write(payload[:3])
                    raise OSError("interrupted fixture write")

            yield InterruptedFile()

    monkeypatch.setattr(life, "NamedTemporaryFile", partial)
    with pytest.raises(OSError, match="interrupted fixture"):
        life.write_new(tmp_path / "complete.json", {"complete": True})
    assert not list(tmp_path.iterdir())


def test_partial_receipt_and_unknown_interrupted_work(checkout, tmp_path):
    plan = Plan.from_dict(spec(checkout))
    with execute(plan, *release(plan), checkout, tmp_path / "r") as run:
        pass
    f = run.folder / "complete.json"
    for data in [b'{"actual":', b"{}"]:
        f.write_bytes(data)  # Damage only the disposable fixture.
        with pytest.raises(ValueError):
            readback(run.folder, digest(data), release(plan)[1])
