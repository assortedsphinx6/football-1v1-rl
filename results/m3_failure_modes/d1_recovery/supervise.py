"""One-shot launchd supervisor for the registered seed-103 pair, with no restart path."""

import argparse
import json
import os
from pathlib import Path
import plistlib
import resource
import runpy
import select
import shutil
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence import (
    ARMS,
    ART,
    HERE,
    ROOT,
    GATE,
    consumption,
    custody,
    read,
    reconcile,
    require,
    save,
    sha,
    verify,
)

LABEL = "org.footballrl.d1-seed103-recovery-v1"
SECONDS = 3240
MIN_FREE = 2**30
MAX_BYTES = 2**30
PINNED = ROOT.parent / "football-1v1-rl/.venv/bin/python"


def boot():
    return (
        subprocess.check_output(["/usr/sbin/sysctl", "-n", "kern.boottime"], text=True).split("}")[
            0
        ]
        + "}"
    )


def launch_job(folder, label, argv, seconds, seal):
    """No KeepAlive, calendar trigger or login installation. Never reuse an output tree."""
    folder.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    save(
        folder / "launch.json",
        dict(
            seal=seal,
            label=label,
            argv=argv,
            boot=boot(),
            started_mono=start,
            deadline_mono=start + seconds,
            wall_unix=time.time(),
        ),
    )
    plist = folder / "job.plist"
    env = {
        k: "1"
        for k in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "BLIS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        )
    }
    cache = folder / "mpl"
    cache.mkdir()
    env["MPLCONFIGDIR"] = str(cache)
    with plist.open("xb") as f:
        plistlib.dump(
            dict(
                Label=label,
                ProgramArguments=argv,
                RunAtLoad=True,
                KeepAlive=False,
                AbandonProcessGroup=False,
                ProcessType="Standard",
                WorkingDirectory=str(ROOT),
                EnvironmentVariables=env,
                StandardOutPath=str(folder / "supervisor.log"),
                StandardErrorPath=str(folder / "supervisor.log"),
            ),
            f,
        )
    domain = f"gui/{os.getuid()}"
    try:
        subprocess.run(["/bin/launchctl", "bootstrap", domain, str(plist)], check=True)
    except BaseException as exc:
        save(folder / "submission-error.json", dict(reason=repr(exc)))
        raise


def group_members():
    listing = subprocess.check_output(["/bin/ps", "-axo", "pid=,pgid="], text=True)
    return [
        pid
        for pid, pgid in (map(int, line.split()) for line in listing.splitlines())
        if pgid == os.getpgrp() and pid != os.getpid()
    ]


def terminate(workers):
    require(os.getpid() == os.getpgrp(), "refuse unrelated process group")
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    os.killpg(os.getpgrp(), signal.SIGTERM)
    for proc in workers:
        try:
            proc.wait(timeout=0.4)
        except subprocess.TimeoutExpired:
            pass
    for pid in group_members():
        try:
            if os.getpgid(pid) == os.getpgrp():
                os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    for proc in workers:
        proc.wait(timeout=2)


def append(path, record):
    with path.open("a") as f:
        f.write(json.dumps(record, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


class Monitor:
    def __init__(self, folder, launch):
        self.folder, self.launch = folder, launch
        self.next_sample = 0.0

    def sample(self, force=False):
        now = time.monotonic()
        require(now < self.launch["deadline_mono"] - 5, "monotonic scientific cutoff")
        if not force and now < self.next_sample:
            return
        self.next_sample = now + 5
        used = sum(p.stat().st_size for p in self.folder.rglob("*") if p.is_file())
        free = shutil.disk_usage(self.folder).free
        members = subprocess.check_output(["/bin/ps", "-axo", "pid=,pgid=,rss=,%cpu="], text=True)
        processes = [
            dict(pid=int(pid), rss_kib=int(rss), cpu_percent=float(cpu))
            for pid, pg, rss, cpu in (line.split() for line in members.splitlines())
            if int(pg) == os.getpgrp()
        ]
        append(
            self.folder / "resources.jsonl",
            dict(
                monotonic=now,
                elapsed=now - self.launch["started_mono"],
                artifact_bytes=used,
                free_bytes=free,
                processes=processes,
                consumption=consumption(self.folder),
            ),
        )
        require(free >= MIN_FREE and used <= MAX_BYTES, "storage ceiling")


def wait_barrier(proc, expected, monitor):
    word = b""
    while not word.endswith(b"\n"):
        monitor.sample()
        ready, _, _ = select.select([proc.stdout], [], [], 0.5)
        if ready:
            part = os.read(proc.stdout.fileno(), 128)
            require(part and len(word) + len(part) <= 128, "worker EOF or excess output")
            word += part
    require(word == expected.encode() + b"\n", "worker barrier " + repr(word))


def run_pair(folder, command, finish):
    """All children inherit the launchd job's own process group, including snapshot evaluators."""
    launch = read(folder / "launch.json")
    require(os.getpid() == os.getpgrp(), "supervisor must own its process group")
    save(
        folder / "identity.json",
        dict(
            pid=os.getpid(),
            pgid=os.getpgrp(),
            parent=os.getppid(),
            boot=boot(),
            started_mono=launch["started_mono"],
            deadline_mono=launch["deadline_mono"],
        ),
    )
    workers = []
    status = {}
    monitor = Monitor(folder, launch)

    def abort(signum, frame):
        raise RuntimeError("supervisor received signal " + str(signum))

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM):
        signal.signal(sig, abort)
    try:
        remain = launch["deadline_mono"] - time.monotonic() - 5
        require(remain > 0 and launch["boot"] == boot(), "expired deadline or changed boot")
        signal.setitimer(signal.ITIMER_REAL, remain)
        monitor.sample(True)
        for arm in ARMS:
            argv = command(arm)
            with (folder / f"{arm}.log").open("xb") as log:
                proc = subprocess.Popen(
                    argv,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=log,
                    env=os.environ | {"D1_RECOVERY_ARM": arm},
                )
            workers.append(proc)
            append(
                folder / "processes.jsonl",
                dict(arm=arm, pid=proc.pid, pgid=os.getpgrp(), argv=argv),
            )
            wait_barrier(proc, "initialized", monitor)
        for phase, name in (("initialized", "initial.json"), ("warmup", "warmup.sha256")):
            files = [folder / f"103-{arm}" / name for arm in ARMS]
            require(files[0].read_bytes() == files[1].read_bytes(), "paired " + phase)
            append(
                folder / "barriers.jsonl",
                dict(phase=phase, sha256=sha(files[0]), monotonic=time.monotonic()),
            )
            for arm, proc in zip(ARMS, workers):
                proc.stdin.write(b"continue\n")
                proc.stdin.flush()
                if phase == "initialized":
                    wait_barrier(proc, "warmup", monitor)
                else:
                    while proc.poll() is None:
                        monitor.sample()
                        time.sleep(0.2)
                    status[arm] = proc.returncode
                    require(proc.returncode == 0, "cell exit " + arm)
        monitor.sample(True)
        data = finish(folder)
        require(time.monotonic() < launch["deadline_mono"] - 5, "analysis deadline")
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        save(
            folder / "complete.json",
            dict(
                exit_codes=status,
                elapsed=time.monotonic() - launch["started_mono"],
                child_user_s=usage.ru_utime,
                child_system_s=usage.ru_stime,
                **data,
            ),
        )
    except BaseException as exc:
        if (folder / "complete.json").exists():
            return
        signal.setitimer(signal.ITIMER_REAL, 0)
        cleanup_error = None
        try:
            terminate(workers)
        except Exception as cleanup:
            cleanup_error = repr(cleanup)
        try:
            debits = consumption(folder)
        except Exception as audit:
            debits = {"readback_error": repr(audit)}
        save(
            folder / "stopped.json",
            dict(
                reason=repr(exc),
                cleanup_error=cleanup_error,
                exit_codes={arm: p.returncode for arm, p in zip(ARMS, workers)},
                elapsed=time.monotonic() - launch["started_mono"],
                consumption=debits,
            ),
        )
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for p in workers:
            p.stdin.close()
            p.stdout.close()


def scientific_finish(folder):
    for arm in ARMS:
        d = folder / f"103-{arm}"
        require(
            read(d / "isolation-complete.json")
            == dict(seed=103, arm=arm, steps=40960, updates=40448),
            "terminal isolation",
        )
    result = reconcile(folder, runpy.run_path(str(GATE / "analysis_d1.py"))["early"])
    manifest = {
        str(p.relative_to(folder)): sha(p)
        for arm in ARMS
        for p in (folder / f"103-{arm}").iterdir()
    }
    save(folder / "manifest.json", manifest)
    return dict(**result, manifest_sha256=sha(folder / "manifest.json"), prior_custody=custody())


def status(folder):
    for name in ("complete.json", "stopped.json"):
        if (folder / name).is_file():
            return dict(receipt=name, **read(folder / name))
    launch = read(folder / "launch.json")
    service = f"gui/{os.getuid()}/{launch['label']}"
    p = subprocess.run(["/bin/launchctl", "print", service], capture_output=True, text=True)
    facts = [
        s.strip()
        for s in p.stdout.splitlines()
        if s.startswith("\t")
        and not s.startswith("\t\t")
        and s.strip().startswith(
            ("state =", "last exit code =", "last terminating signal =", "pid =")
        )
    ]
    changed = launch["boot"] != boot()
    exited = any(
        x.startswith(("last exit code =", "last terminating signal =")) and "never exited" not in x
        for x in facts
    )
    if changed or (p.returncode == 0 and not any(x.startswith("pid =") for x in facts) and exited):
        # launchctl may have observed exit between our initial file check and its response.
        for name in ("complete.json", "stopped.json"):
            if (folder / name).exists():
                return dict(receipt=name, **read(folder / name))
        data = dict(
            reason=(
                "boot changed" if changed else "launchd recorded exit without supervisor receipt"
            ),
            service_facts=facts,
            elapsed=None,
            consumption=consumption(folder),
        )
        try:
            save(folder / "stopped.json", data)
        except FileExistsError:
            return read(folder / "stopped.json")
        return data
    return dict(service_facts=facts, launchctl_code=p.returncode, consumption=consumption(folder))


def main():
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--release", metavar="SHA256")
    group.add_argument("--verify-only", action="store_true")
    group.add_argument("--job", action="store_true")
    group.add_argument("--status", action="store_true")
    args = ap.parse_args()
    require(
        sys.flags.isolated and __debug__ and Path(sys.executable) == PINNED,
        "pinned -IB interpreter",
    )
    if args.status:
        print(json.dumps(status(ART), indent=2))
        return
    seal = args.release or sha(HERE / "registration.json")
    verify(seal)
    if args.job:
        require(
            os.getppid() == 1 and read(ART / "launch.json")["seal"] == seal,
            "launchd release boundary",
        )
        run_pair(
            ART,
            lambda arm: [sys.executable, "-IB", str(HERE / "worker.py"), "--arm", arm],
            scientific_finish,
        )
        return
    prior = custody()
    # Check the same module origins and installed pins the native subprocesses will use.
    runpy.run_path(str(GATE / "run.py"))["checked_sources"]()
    require(not ART.exists(), "recovery namespace occupied")
    if args.verify_only:
        print(json.dumps(dict(seal=seal, prior=prior, scientific_encounters=0)))
        return
    require(shutil.disk_usage(ROOT).free >= 2 * 2**30, "initial storage")
    listing = subprocess.check_output(["/bin/ps", "-axo", "command="], text=True)
    require(
        not any(
            "gate_d1/run.py" in line
            and ("--worker" in line or "--released-six-cells" in line or "--snapshot" in line)
            for line in listing.splitlines()
        ),
        "live native D1 worker",
    )
    launch_job(
        ART, LABEL, [sys.executable, "-IB", str(Path(__file__).resolve()), "--job"], SECONDS, seal
    )
    print("One-shot job submitted:", LABEL)


if __name__ == "__main__":
    main()
