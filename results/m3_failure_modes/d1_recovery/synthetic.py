"""OS lifecycle and accounting tests with handwritten bytes and fake workers only."""

import argparse
import csv
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence import (
    ARMS,
    ART,
    HERE,
    ROOT,
    STEPS,
    consumption,
    meter,
    read,
    reconcile,
    require,
    save,
    sha,
)
from supervise import launch_job, run_pair, status
from worker import Journal, restricted_snapshot

SELF = str(Path(__file__).resolve())
TEST_ROOT = ROOT / "artifacts/d1-recovery-synthetic"
MODES = ("success", "mismatch", "timeout", "guardian-loss")


def fake_worker(folder, mode, arm):
    d = folder / f"103-{arm}"
    d.mkdir()
    (d / "initial.json").write_text("same\n")
    print("initialized", flush=True)
    require(input() == "continue", "initial barrier")
    (d / "warmup.sha256").write_text(arm if mode == "mismatch" else "same")
    print("warmup", flush=True)
    require(input() == "continue", "warmup barrier")
    if mode in ("timeout", "guardian-loss"):
        child = subprocess.Popen([sys.executable, "-IB", "-c", "import time; time.sleep(90)"])
        save(folder / "grandchild.json", dict(pid=child.pid, pgid=os.getpgrp()))
        if mode == "guardian-loss":
            os.kill(os.getppid(), signal.SIGKILL)
        child.wait()
    (folder / f"{arm}-training.meter").write_bytes(b"RrSsSt")


def fake_job(folder, mode):
    require(folder.parent.parent == TEST_ROOT and os.getppid() == 1, "synthetic job boundary")
    # Prevent a fast job from finishing before the original submitter returns.
    if mode == "success":
        time.sleep(2)
    run_pair(
        folder,
        lambda arm: [sys.executable, "-IB", SELF, "worker", str(folder), mode, arm],
        lambda p: dict(consumption=consumption(p), fixture="synthetic only"),
    )


def unit_tests(folder):
    # Journal records a completed call and preserves a single unresolved intent.
    class Toy:
        def reset(self, **kw):
            return "obs", {}

        def step(self, action):
            if action == "fail":
                raise RuntimeError("fixture")
            return "obs", 0, True, False, {}

    j = Journal(folder / "test.meter", 2, 1, 11)
    env = j.observe(Toy)()
    env.reset(options={"scenario_id": 11})
    env.step("ok")
    try:
        env.step("fail")
    except RuntimeError:
        pass
    j.file.close()
    require(
        meter(folder / "test.meter")
        == dict(resets=1, steps=1, terminals=1, pending_step=1, pending_reset=0),
        "intent readback",
    )
    # Exercise the private dispatch boundary without invoking the native cell or
    # evaluator. Journal the actual return value of a toy environment unchanged.
    import types
    from unittest.mock import patch
    import worker

    adapter = folder / "adapter"
    adapter.mkdir()
    save(adapter / "launch.json", dict(seal="fixture"))
    save(adapter / "identity.json", dict(pid=os.getpgrp(), pgid=os.getpgrp()))
    cfg = adapter / "config.json"
    save(cfg, {"fixture": True})
    calls = []

    def fake_cell(config, seed, stream, arm):
        require((config, seed, stream, arm) == ({"fixture": True}, 103, 39103, "auto"), "dispatch")
        require(__file__ == worker.__file__, "evaluator subprocess redirect")
        (ART / "103-auto").mkdir()
        e = ResearchEnv()
        require(e.reset() == ("obs", {}), "training reset return")
        e.step("ok")
        calls.append("cell")

    def fake_eval(path, digest, bank):
        require(path.parent == adapter / "103-auto" and bank == "diagnostic", "evaluate routing")
        e = FootballEnv()
        e.reset(options={"scenario_id": 950020000})
        e.step("ok")
        calls.append("eval")

    # Each fixture function has isolated module globals, like the authenticated runpy driver.
    def cloned(fn):
        return types.FunctionType(
            fn.__code__, dict(fn.__globals__), fn.__name__, fn.__defaults__, fn.__closure__
        )

    native = dict(
        cell=cloned(fake_cell),
        evaluate=cloned(fake_eval),
        ResearchEnv=Toy,
        FootballEnv=Toy,
        checked_sources=lambda: None,
        CONFIG=cfg,
        torch=types.SimpleNamespace(
            set_num_threads=lambda n: None, set_num_interop_threads=lambda n: None
        ),
    )
    native["cell"].__globals__["ResearchEnv"] = Toy
    with (
        patch.object(worker, "ART", adapter),
        patch.object(worker, "verify", lambda seal: None),
        patch.object(worker.runpy, "run_path", lambda _: native),
        patch.dict(os.environ, D1_RECOVERY_ARM="auto"),
    ):
        with (
            patch.object(sys, "argv", ["worker", "--arm", "auto"]),
            patch.object(os, "getppid", os.getpgrp),
        ):
            worker.main()
        snap = adapter / "103-auto/snapshot-0.pt"
        snap.write_bytes(b"toy")
        save(snap.with_suffix(".json"), dict(sha256=sha(snap)))
        with (
            patch.object(
                sys,
                "argv",
                ["worker", "--snapshot", str(snap), "--digest", sha(snap), "--bank", "diagnostic"],
            ),
            patch.object(os, "getppid", os.getpid),
        ):
            worker.main()
    require(
        calls == ["cell", "eval"] and meter(adapter / "auto-training.meter")["steps"] == 1,
        "adapter witnesses",
    )
    d = folder / "103-auto"
    d.mkdir()
    p = d / "snapshot-0.pt"
    p.write_text("synthetic")
    save(p.with_suffix(".json"), dict(sha256=sha(p)))
    restricted_snapshot(p, "diagnostic", sha(p), "auto", folder)
    for bad, bank, arm in [
        (p, "fresh", "auto"),
        (p, "diagnostic", "auto_0.01"),
        (HERE / "snapshot-0.pt", "diagnostic", "auto"),
        (folder / "102-auto" / p.name, "diagnostic", "auto"),
    ]:
        try:
            restricted_snapshot(bad, bank, sha(p), arm, folder)
        except ValueError:
            continue
        raise AssertionError("invalid evaluation accepted")

    # Complete synthetic handoff: no simulator, real evaluation, RNG or optimizer.
    fixture = folder / "census"
    fixture.mkdir()
    for arm in ARMS:
        d = fixture / f"103-{arm}"
        d.mkdir()
        (fixture / f"{arm}-training.meter").write_bytes(b"Rr" + b"Ss" * 40960)
        for name, size in [
            ("insertions.bin", 40960 * 144),
            ("updates.f64", 40448 * 120),
            ("minibatches.bin", 40448 * 64 * 97),
        ]:
            with (d / name).open("xb") as f:
                f.truncate(size)
        for step in STEPS:
            snap = d / f"snapshot-{step}.pt"
            snap.write_text("mock")
            save(snap.with_suffix(".json"), dict(sha256=sha(snap)))
            for bank in (("diagnostic", "fresh") if step == 40960 else ("diagnostic",)):
                start = 950020000 if bank == "diagnostic" else 950021000
                wins = (14 if step == 0 else 0) if arm == "auto_0.01" else 0
                save(
                    snap.with_suffix("." + bank + ".json"),
                    [[start + i, 1, "save" if i < wins else "goal"] for i in range(100)],
                )
                snap.with_suffix("." + bank + ".meter").write_bytes(b"RrSt" * 100)

    def early(c):
        return (c[0] + 2 * c[1] + c[2]) / 4, max(0, c[0] - min(c[1:3]))

    result = reconcile(fixture, early)
    require(
        result["paired_gains_pp"] == [8.75, 2.75, 3.5] and result["rescue"], "inclusive threshold"
    )
    data = read(d / "snapshot-0.diagnostic.json")
    data[0][2] = "goal"
    (d / "snapshot-0.diagnostic.json").write_text(json.dumps(data))
    require(not reconcile(fixture, early)["rescue"], "below threshold")
    (d / "snapshot-0.diagnostic.meter").write_bytes(b"RrSt" * 99)
    try:
        reconcile(fixture, early)
    except ValueError:
        return
    raise AssertionError("incomplete debit accepted")


def submit():
    TEST_ROOT.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="os-", dir=TEST_ROOT))
    print(folder, flush=True)
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        unit_tests(Path(scratch))
    for mode in MODES:
        d = folder / mode
        launch_job(
            d,
            "org.footballrl.test." + folder.name + "." + mode,
            [sys.executable, "-IB", SELF, "job", str(d), mode],
            18 if mode == "timeout" else 60,
            "SYNTHETIC",
        )
    save(folder / "submitter.json", dict(pid=os.getpid(), time_mono=time.monotonic()))
    print("synthetic submission finished", flush=True)


def verify_jobs(folder):
    result = {}
    for mode in MODES:
        d = folder / mode
        data = status(d)
        expected = "complete.json" if mode == "success" else "stopped.json"
        require((d / expected).is_file(), f"{mode} terminal receipt absent: {data}")
        job = read(d / "identity.json")
        require(job["parent"] == 1 and job["pgid"] == job["pid"], "detached OS group")
        if mode == "success":
            require(data["exit_codes"] == {"auto": 0, "auto_0.01": 0}, "synthetic exit")
            require(
                job["started_mono"] + data["elapsed"]
                > read(folder / "submitter.json")["time_mono"],
                "submitter isolation",
            )
        elif mode == "mismatch":
            require("paired warmup" in data["reason"], "barrier stop")
        elif mode == "timeout":
            require("signal" in data["reason"] or "cutoff" in data["reason"], "deadline stop")
        else:
            require("launchd recorded exit" in data["reason"], "abrupt supervisor postmortem")
        if mode in ("timeout", "guardian-loss"):
            pid = read(d / "grandchild.json")["pid"]
            try:
                pg = os.getpgid(pid)
            except ProcessLookupError:
                pg = None
            require(pg != job["pgid"], "live descendant after stop")
        result[mode] = dict(
            receipt=expected,
            reason=data.get("reason"),
            supervisor_pid=job["pid"],
            parent=job["parent"],
            elapsed=data.get("elapsed"),
            deadline_mono=job["deadline_mono"],
        )
    for mode in MODES:
        service = f"gui/{os.getuid()}/" + read(folder / mode / "launch.json")["label"]
        subprocess.run(["/bin/launchctl", "bootout", service], check=True)
    print(
        json.dumps(dict(lifecycle=result, scientific_encounters=0, optimizer_updates=0), indent=2)
    )


if __name__ == "__main__":
    op, *args = sys.argv[1:]
    if op == "submit":
        submit()
    elif op == "verify":
        verify_jobs(Path(args[0]))
    elif op == "job":
        fake_job(Path(args[0]), args[1])
    elif op == "worker":
        fake_worker(Path(args[0]), args[1], args[2])
    else:
        raise ValueError(op)
