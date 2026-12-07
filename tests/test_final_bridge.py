"""F2 bridge tests with manufactured assignments, rows and local control evidence."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time

import pytest

from football_rl.research import final_jobs as jobs, final_terminal as terminal
from football_rl.research.final_watch import audit_cells, total_bytes, watchdog
from football_rl.research.final_worker import run_cell
from football_rl.research.protocol import digest
from test_final_pilot_data import manufactured_pilot_view


def test_terminal_registry_and_timeout(tmp_path, capsys):
    control, root = tmp_path / "control", tmp_path / "custody"
    args = ["--root", str(root), "--control", str(control)]
    terminal.main([*args, "init"])
    terminal.main([*args, "status", "manufactured"])
    assert json.loads(capsys.readouterr().out.splitlines()[-1]) == {"state": "unissued"}
    assert not root.exists()
    with (tmp_path / "log").open("xb") as log:
        report = watchdog(
            [
                sys.executable,
                "-c",
                "import sys,time;sys.stdin.read();print('started',flush=True);time.sleep(5)",
            ],
            {},
            log,
            0.5,
            lambda: None,
            os.environ,
        )
    assert report["process_group_empty"] and report["exit_code"] != 0
    assert (
        "deadline" in report["reason"] and (tmp_path / "log").read_text() == "started\n"
    )
    assert total_bytes(tmp_path, control) == total_bytes(tmp_path)


@pytest.fixture
def toy_jobs(tmp_path, monkeypatch):
    """Keep the approved cardinalities but replace all physical and RNG coordinates."""
    physical = {
        "train-ppo": [0, 2050],
        "train-sac": [3000, 5050],
        "iid": [6000, 6032],
        "held-out": [6100, 6116],
    }
    roles = {
        key: [7000 + i, 7001 + i]
        for i, key in enumerate(jobs.PILOT["hosts"]["A"]["rng"])
    }
    monkeypatch.setitem(jobs.PILOT["hosts"], "A", dict(physical=physical, rng=roles))
    monkeypatch.setattr(
        jobs.Scenario,
        "from_id",
        classmethod(lambda cls, sid, c: cls(10.0, 0.5, 5.0, 20.0, 8.0, -0.75)),
    )
    jobs.latent.cache_clear()
    view = manufactured_pilot_view(tmp_path, monkeypatch)
    runtime = jobs.store(tmp_path, "runtime", ["manufactured"])
    j = jobs.Jobs(
        tmp_path, "manufactured", "A", runtime, 900, 2**30, physical, roles, pilot=True
    )
    for algo in ("bc", "iql", "ppo", "sac"):
        j.fits(algo, 0, {"B": view, "D": view})
    j.evaluation("timing", {"heuristic.greedy@0": j.controller_refs["greedy"]})
    yield j
    jobs.latent.cache_clear()


def test_native_dispatch_and_independent_receipts(toy_jobs):
    j = toy_jobs
    root = j.root
    reg = dict(j.record({}), status="registered")
    assert len(reg["cells"]) == 14
    timing = [n for n in reg["order"] if n.startswith("timing.")]
    assert len(timing) == 6 and all(
        len(reg["cells"][n]["schedule"]) == 16 for n in timing
    )
    reg_ref = jobs.put(root, "manufactured.json", reg)
    grant = dict(
        registration_sha256=reg_ref.sha256,
        release_sha256=digest(b"manufactured-only"),
        claim_id="manufactured",
        runtime_sha256=j.runtime.sha256,
        host_id="A",
        end_unix=time.time() + 160,
    )
    folder = root / "work" / "manufactured"
    folder.mkdir(parents=True)
    # Sample both timing banks, both versions and each native optimizer family.
    selected = [timing[0], timing[-1], "ppo.0.B", "sac.0.D", "bc.0.B", "iql.0.D"]
    for name in selected:
        (folder / (name + ".entry.json")).write_text("{}")
        run_cell(name, j.cells[name], reg, grant, root, folder / name)
    measured = dict(external_wall_seconds=160.0, external_peak_rss_bytes=0)
    verified, history, sums, errors = audit_cells(root, reg, reg_ref, grant, measured)
    assert set(verified) == set(selected[:4]), errors
    assert sums["train_steps"] == 4096 and sums["supervised_batches"] == 16
    assert sums["offline_batches"] == 16 and sums["assessment_attempts"] == 32
    for name in selected[4:]:
        assert history[name]["completed"]["offline_rows"] == 1024
        # Independent R6 requires the real M4 digests and rejects synthetic substitutes.
        assert "historical origin" in errors[name], errors[name]
    for name in set(reg["order"]) - set(selected):
        assert not history[name]["entered"] and errors[name] == "not entered"


def test_production_collection_and_endpoint_plan(tmp_path, monkeypatch):
    monkeypatch.setattr(
        jobs,
        "latent",
        lambda sid: dict(
            start_x=10.0,
            start_y=0.5,
            dribble_speed=5.0,
            shot_speed=20.0,
            release_distance=8.0,
            target_y=-0.75,
        ),
    )
    physical, rng = jobs.production_pools(10000)
    runtime = jobs.store(tmp_path, "runtime", ["manufactured"])
    j = jobs.Jobs(
        tmp_path, "collect", "A", runtime, 100, 2**20, physical, rng, pilot=False
    )
    j.collection()
    assert [len(cell["schedule"]) for cell in j.cells.values()] == [2100, 2100]
    for stage, expected in (
        ("endpoint", 74752),
        ("diagnostic", 10240),
        ("hybrid", 4096),
    ):
        j = jobs.Jobs(
            tmp_path, stage, "A", runtime, 100, 2**20, physical, rng, pilot=False
        )
        actors = {
            f"{case.actor}@{case.checkpoint}": runtime
            for case in jobs.assessment_slots(jobs.DESIGN)
            if case.stage == stage
        }
        j.evaluation(stage, actors)
        assert sum(len(cell["cases"]) for cell in j.cells.values()) == expected
