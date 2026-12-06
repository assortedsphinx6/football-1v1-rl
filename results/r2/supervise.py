"""Exclusive one-shot R2a supervisor. The watchdog covers initialization through readback."""

import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ART = ROOT / "artifacts/r2a-retention-v1"


def receipt(name, data):
    with (ART / name).open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def main(seal):
    launch = json.loads((ART.with_name("r2a-launch-v1") / "launch.json").read_bytes())
    if launch["seal"] != seal:
        raise RuntimeError("launch custody")
    start = launch["wall_unix"]
    mono = launch["started_mono"]

    def interrupted(signum, frame):
        raise RuntimeError(f"supervisor signal {signum}")

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, interrupted)
    if (
        seal != hashlib.sha256((HERE / "registration.json").read_bytes()).hexdigest()
        or shutil.disk_usage(ROOT).free < 2 * 2**30
    ):
        raise RuntimeError("seal or entry storage")
    ART.mkdir(parents=True, exist_ok=False)
    receipt(
        "entry.json",
        dict(
            seal=seal,
            started_unix=start,
            supervisor=os.getpid(),
            free_bytes=shutil.disk_usage(ROOT).free,
            commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
        ),
    )
    worker = None
    with (ART / "worker.log").open("x") as log:
        try:
            worker = subprocess.Popen(
                [sys.executable, "-IB", str(HERE / "experiment.py"), "--seal", seal],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            receipt(
                "identity.json",
                dict(pid=worker.pid, pgid=worker.pid, supervisor=os.getpid()),
            )
            with (ART / "resources.jsonl").open("x", buffering=1) as f:
                while worker.poll() is None:
                    elapsed = max(time.time() - start, time.monotonic() - mono)
                    if elapsed >= 10790:
                        raise TimeoutError("external ceiling")
                    sample = subprocess.run(
                        ["ps", "-o", "rss=,time=,%cpu=", "-p", str(worker.pid)],
                        capture_output=True,
                        text=True,
                    )
                    f.write(
                        json.dumps(
                            [
                                elapsed,
                                shutil.disk_usage(ROOT).free,
                                sample.stdout.strip(),
                            ]
                        )
                        + "\n"
                    )
                    try:
                        worker.wait(timeout=min(10, 10790 - elapsed))
                    except subprocess.TimeoutExpired:
                        pass
            if worker.returncode or not (ART / "complete.json").is_file():
                raise RuntimeError(f"worker returned {worker.returncode}")
            receipt(
                "success.json",
                dict(
                    wall_s=time.time() - start,
                    monotonic_s=time.monotonic() - mono,
                    exit_code=worker.returncode,
                ),
            )
        except BaseException as err:
            if worker and worker.poll() is None:
                os.killpg(worker.pid, signal.SIGKILL)
                worker.wait(timeout=4)
            receipt("stopped.json", dict(reason=repr(err), wall_s=time.time() - start))
            raise


if __name__ == "__main__":
    main(sys.argv[1])
