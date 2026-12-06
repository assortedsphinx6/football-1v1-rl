"""Single-use R5a supervisor; run only on the registered branch and sealed tree."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import platform
import shutil
import subprocess
import sys
import time
from football_rl.offline_data import ROOT, file_hash, require, write_json


def main(sealed):
    start = time.time()
    out = ROOT / "artifacts/r5a-v1"
    git = lambda *a: subprocess.check_output(["git", *a], cwd=ROOT, text=True).strip()
    require(
        git("rev-parse", "HEAD") == sealed and not git("status", "--porcelain"),
        "sealed clean source",
    )
    require(
        git("branch", "--show-current") == "research-r5-offline-v1", "research branch"
    )
    disk = shutil.disk_usage(ROOT).free
    require(disk >= 2 * 2**30, "disk")
    vm = subprocess.check_output(["vm_stat"], text=True)
    page = int(re.search(r"page size of (\d+)", vm)[1])
    reclaimable = page * sum(
        int(re.search("Pages " + k + r":\s+(\d+)", vm)[1])
        for k in ("free", "inactive", "speculative")
    )
    require(reclaimable >= 1024**3, "less than 1 GiB free plus reclaimable memory")
    out.mkdir(parents=True, exist_ok=False)
    variables = {
        k: "1"
        for k in (
            "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "BLIS_NUM_THREADS",
        )
    }
    environment = dict(
        os.environ,
        **variables,
        PYTHONPATH=str(ROOT / "src"),
        MPLCONFIGDIR=str(ROOT / "artifacts/r5prep/mpl"),
    )
    sources = [
        *sorted((ROOT / "src/football_rl").rglob("*.py")),
        *sorted((ROOT / "scripts/r5a").glob("*.py")),
        ROOT / "configs/m4_offline.json",
        ROOT / "configs/r5a_assignments.json",
        ROOT / "configs/m3_official.json",
    ]
    seal = out / "launch.json"
    write_json(
        seal,
        dict(
            head=sealed,
            tree=git("rev-parse", "HEAD^{tree}"),
            wall_start=start,
            deadline=start + 10800,
            free_bytes=disk,
            free_inactive_speculative_bytes=reclaimable,
            threads=variables,
            python=platform.python_version(),
            machine=platform.machine(),
            os=platform.platform(),
            versions={
                k: version(k)
                for k in ("numpy", "torch", "stable-baselines3", "gymnasium")
            },
            hashes={p.relative_to(ROOT).as_posix(): file_hash(p) for p in sources},
        ),
    )
    frozen_digest = None
    times = {}
    for stage in ("collect", "fit", "assess", "readback"):
        if frozen_digest is not None:
            require(
                file_hash(out / "frozen.json") == frozen_digest, "dataset pair changed"
            )
        before = time.time()
        script = ROOT / "scripts/r5a"
        args = (
            [str(script / "readback.py")]
            if stage == "readback"
            else [str(script / "study.py"), stage, "--seal", file_hash(seal)]
        )
        with subprocess.Popen(
            [sys.executable, *args], cwd=ROOT, env=environment
        ) as proc:
            while proc.poll() is None:
                if time.time() >= start + 10800:
                    proc.kill()
                    raise TimeoutError("registered external ceiling")
                time.sleep(0.2)
            require(proc.returncode == 0, stage + " stopped; retain partial output")
        if stage == "collect":
            frozen_digest = file_hash(out / "frozen.json")
            write_json(
                out / "dataset_pair_receipt.json",
                dict(sha256=frozen_digest, authenticated_at=time.time()),
            )
        times[stage] = time.time() - before
        print(stage, "completed", times[stage], flush=True)
    write_json(
        out / "timing.json",
        dict(stages=times, total_external_seconds=time.time() - start),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--registered-commit", required=True)
    main(parser.parse_args().registered_commit)
