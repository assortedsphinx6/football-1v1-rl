"""Local one-shot host supervisor. Inspect capacity with --check before claiming a run."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ART = ROOT / "artifacts/r6-v2"
THREADS = [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
]


def write(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def competitors(own=()):
    busy = []
    for proc in psutil.process_iter(["pid", "name", "username"]):
        if (
            proc.pid in {os.getpid(), *own}
            or "python" not in (proc.info["name"] or "").lower()
        ):
            continue
        if proc.info["username"] != psutil.Process().username():
            continue
        try:
            argv = proc.cmdline()
            cwd = Path(proc.cwd())
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
        if not (
            cwd.is_relative_to(ROOT.parent) or any(str(ROOT.parent) in a for a in argv)
        ):
            continue
        args = [Path(a).name for a in argv[1:]]
        if any(
            s in args
            for s in (
                "supervise.py",
                "experiment.py",
                "worker.py",
                "watchdog.py",
                "pilot.py",
                "run.py",
                "launch.py",
                "collect",
                "fit",
                "train",
                "--run",
                "--execute",
                "football_rl.official",
                "football_rl.offline_collect_r5",
                "football_rl.offline_fit",
            )
        ):
            busy.append(
                {
                    "pid": proc.pid,
                    "checkout": cwd.name,
                    "entry": next((a for a in args if a.endswith(".py")), "module"),
                }
            )
    return busy


def capacity(own=()):
    battery = psutil.sensors_battery()
    return dict(
        available=psutil.virtual_memory().available,
        free=psutil.disk_usage(ROOT).free,
        ac=bool(battery and battery.power_plugged),
        competitors=competitors(own),
    )


def eligible(state, spec):
    return (
        state["ac"]
        and not state["competitors"]
        and state["available"] >= spec["ram_min"]
        and state["free"] >= spec["disk_min"]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--seal")
    opt = parser.parse_args()
    reg = (HERE / "registration.json").read_bytes()
    spec = json.loads(reg)
    before = capacity()
    if opt.check:
        print(json.dumps(dict(eligible=eligible(before, spec), **before)))
        return
    if not eligible(before, spec) or hashlib.sha256(reg).hexdigest() != opt.seal:
        raise ValueError("entry capacity or seal")
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    published = subprocess.check_output(
        ["git", "rev-parse", "origin/qa-r6-compute-readiness"], cwd=ROOT, text=True
    ).strip()
    if head != published or subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=ROOT
    ):
        raise ValueError("entry requires clean, published registration")
    for name, sha in spec["sha256"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != sha:
            raise ValueError(f"sealed input {name}")
    child = None
    t = time.monotonic()
    wall = time.time()
    ART.mkdir(exist_ok=False)
    write(
        ART / "entry.json",
        dict(commit=head, seal=opt.seal, time_unix=wall, capacity=before),
    )

    def stop(sig, frame):
        raise RuntimeError(f"external stop {sig}")

    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT, signal.SIGALRM):
        signal.signal(sig, stop)
    signal.alarm(spec["wall_s"] - 3)
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT / "src"),
        PYTORCH_ENABLE_MPS_FALLBACK="0",
        MPLCONFIGDIR=str(ART / "mpl"),
        **dict.fromkeys(THREADS, "1"),
    )
    try:
        with (ART / "samples.jsonl").open("x", buffering=1) as samples:
            for slot in spec["devices"]:
                state = capacity()
                if not eligible(state, spec):
                    raise RuntimeError("device entry resources changed")
                folder = ART / slot
                folder.mkdir()
                write(
                    folder / "entry.json",
                    dict(slot=slot, seal=opt.seal, elapsed_s=time.monotonic() - t),
                )
                with (folder / "worker.log").open("x") as log:
                    child = subprocess.Popen(
                        [
                            sys.executable,
                            str(HERE / "pilot.py"),
                            slot,
                            opt.seal,
                            str(folder),
                        ],
                        cwd=ROOT,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    while child.poll() is None:
                        try:
                            rss = psutil.Process(child.pid).memory_info().rss
                        except psutil.NoSuchProcess:
                            break
                        state = capacity([child.pid])
                        samples.write(
                            json.dumps(
                                dict(
                                    slot=slot,
                                    elapsed_s=time.monotonic() - t,
                                    rss=rss,
                                    host_cpu_pct=psutil.cpu_percent(),
                                    **state,
                                )
                            )
                            + "\n"
                        )
                        if (
                            state["competitors"]
                            or not state["ac"]
                            or state["free"] < spec["disk_min"]
                            or state["available"] < spec["ram_floor"]
                        ):
                            raise RuntimeError(
                                "resource/occupancy changed during pilot"
                            )
                        try:
                            child.wait(timeout=1)
                        except subprocess.TimeoutExpired:
                            pass
                    if child.wait() != 0 or not (folder / "readback.json").is_file():
                        raise RuntimeError(f"{slot} worker failed")
                write(
                    folder / "exit.json",
                    dict(elapsed_s=time.monotonic() - t, exit_code=child.returncode),
                )
        # A separate reader reconciles native checkpoint tensors, counters and reset journals.
        with (
            (ART / "independent.json").open("x") as output,
            (ART / "audit.log").open("x") as errors,
        ):
            child = subprocess.Popen(
                [sys.executable, str(HERE / "readback.py"), str(ROOT)],
                env=env,
                cwd=ROOT,
                stdout=output,
                stderr=errors,
                start_new_session=True,
            )
            if child.wait() != 0:
                raise RuntimeError("independent checkpoint or ledger readback failed")
        previous = json.loads((HERE / "launch_v1/readback.json").read_bytes())[
            "external_s"
        ]
        write(
            ART / "complete.json",
            dict(
                wall_s=time.time() - wall,
                monotonic_s=time.monotonic() - t,
                v1_s=previous,
                cumulative_s=previous + (time.monotonic() - t),
                seal=opt.seal,
                commit=head,
                slots=list(spec["devices"]),
            ),
        )
    except BaseException as e:
        if child and child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
        write(
            ART / "stopped.json", dict(reason=repr(e), elapsed_s=time.monotonic() - t)
        )
        raise
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    main()
