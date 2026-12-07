"""Read local machine metadata. No environment construction, training or network I/O."""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

PACKAGES = (
    "torch",
    "numpy",
    "gymnasium",
    "stable-baselines3",
    "matplotlib",
    "setuptools",
    "psutil",
)
THREADS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
)


def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def command(*args):
    try:
        return subprocess.check_output(
            args, text=True, stderr=subprocess.DEVNULL, timeout=12
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def probe(host_id, checkout):
    original = {k: os.environ.get(k) for k in THREADS}
    os.environ.update(dict.fromkeys(THREADS, "1"))
    packages = {}
    for package in PACKAGES:
        try:
            dist = metadata.distribution(package)
            record = next(
                (dist.locate_file(p) for p in dist.files or () if p.name == "RECORD"),
                None,
            )
            packages[package] = dict(
                version=dist.version,
                record_sha256=hash_file(record) if record else None,
            )
        except metadata.PackageNotFoundError:
            packages[package] = None
    import_status = {}
    hashes = {
        "python": hash_file(Path(sys.executable)),
        "inventory.py": hash_file(Path(__file__)),
    }
    backend = {}
    try:
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        backend = dict(
            torch_threads=torch.get_num_threads(),
            interop_threads=torch.get_num_interop_threads(),
            mps_built=torch.backends.mps.is_built(),
            mps_available=torch.backends.mps.is_available(),
            cuda_built=torch.version.cuda,
            cuda_available=torch.cuda.is_available(),
            cuda_devices=[
                torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
            ],
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
            torch_config=torch.__config__.show(),
        )
        hashes["torch._C"] = hash_file(Path(torch._C.__file__))
        import_status["torch"] = True
    except (ImportError, OSError, RuntimeError) as exc:
        import_status["torch"] = type(exc).__name__
    try:
        from numpy._core import _multiarray_umath

        hashes["numpy._multiarray_umath"] = hash_file(Path(_multiarray_umath.__file__))
        import gymnasium, stable_baselines3

        import_status["gym_sb3_numpy"] = True
    except (ImportError, OSError, RuntimeError) as exc:
        import_status["gym_sb3_numpy"] = type(exc).__name__
    avail = total = ac = cores = None
    processes = []
    try:
        import psutil

        memory = psutil.virtual_memory()
        avail, total, cores = (
            memory.available,
            memory.total,
            psutil.cpu_count(logical=False),
        )
        battery = psutil.sensors_battery()
        if battery is not None:
            ac = battery.power_plugged
        for proc in psutil.process_iter(["pid", "name", "create_time"]):
            if (
                proc.pid == os.getpid()
                or "python" not in (proc.info["name"] or "").lower()
            ):
                continue
            # Publish only process identity. Operators resolve unknown workers locally.
            processes.append(dict(pid=proc.pid, start_unix=proc.info["create_time"]))
    except (ImportError, AttributeError, OSError) as exc:
        import_status["psutil"] = type(exc).__name__
    services = None
    cpu = platform.processor() or platform.machine()
    gpu = []
    if sys.platform == "darwin":
        cpu = command("sysctl", "-n", "machdep.cpu.brand_string") or cpu
        display = command("system_profiler", "SPDisplaysDataType", "-json")
        if display:
            gpu = [
                r.get("sppci_model") or r.get("_name")
                for r in json.loads(display)["SPDisplaysDataType"]
            ]
        launch = command("launchctl", "list")
        if launch is not None:
            services = {
                v[2]: v[0]
                for line in launch.splitlines()
                if len(v := line.split()) == 3 and v[2].startswith("org.footballrl.")
            }
    elif sys.platform == "win32":
        gpu_output = command(
            "powershell",
            "-NoProfile",
            "-Command",
            "(Get-CimInstance Win32_VideoController).Name",
        )
        gpu = gpu_output.splitlines() if gpu_output else []
    else:
        adapters = command("lspci")
        gpu = [
            s
            for s in (adapters or "").splitlines()
            if any(x in s for x in ("VGA", "3D controller", "Display controller"))
        ]
    return dict(
        schema="football-f1-host/v1",
        host_id=host_id,
        measured_utc=datetime.now(timezone.utc).isoformat(),
        checkout_commit=command("git", "-C", str(checkout), "rev-parse", "HEAD"),
        os=platform.platform(),
        arch=platform.machine(),
        cpu=cpu,
        gpu=gpu,
        logical_cpus=os.cpu_count(),
        physical_cpus=cores,
        available_ram_bytes=avail,
        total_ram_bytes=total,
        disk_free_bytes=shutil.disk_usage(checkout).free,
        ac_power=ac,
        python=platform.python_version(),
        packages=packages,
        runtime_hashes=hashes,
        backend=backend,
        imports=import_status,
        previous_thread_environment=original,
        thread_environment={k: os.environ[k] for k in THREADS},
        other_python=processes,
        historical_services=services,
        private_transfer_consent=False,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--host", choices=("A", "B"), required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    data = probe(args.host, Path(__file__).resolve().parents[2])
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
