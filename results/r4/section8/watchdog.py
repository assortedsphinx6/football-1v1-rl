"""One invocation. Run from the clean, published registration checkout."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

base = Path("artifacts/reactive-feint-v1")
output = base / "section-8-fresh-1980100000"
approval = base / "owner-1980100000.json"
evidence = base / "timing-1980100000"
limits = dict.fromkeys(("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS",
                        "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
                        "BLIS_NUM_THREADS", "GOTO_NUM_THREADS"), "1")
env = {**os.environ, **limits, "PYTHONPATH": "src", "PYTHONDONTWRITEBYTECODE": "1"}
import shutil
assert shutil.disk_usage(".").free >= 2 * 1024**3
assert not output.exists()
evidence.mkdir(exist_ok=False)
start = time.monotonic()
deadline = start + 1800
receipt = dict(start_utc=datetime.now(timezone.utc).isoformat(), ceiling_s=1800,
               thread_environment=limits, python=sys.executable, phases=[])
try:
    for mode in ("collect", "verify"):
        args = [sys.executable, "-B", "-m", "football_rl.reactive_feint_section8",
                mode, "--stage", "section-8", "--output", str(output)]
        if mode == "collect":
            args += ["--approval", str(approval)]
        phase = dict(mode=mode, argv=args, start_offset_s=time.monotonic()-start)
        receipt["phases"].append(phase)
        with (evidence / (mode + ".json")).open("xb") as stdout, (evidence / (mode + ".stderr")).open("xb") as stderr:
            process = subprocess.Popen(args, stdout=stdout, stderr=stderr, env=env, start_new_session=True)
            try:
                code = process.wait(timeout=max(0, deadline-time.monotonic()))
            except BaseException:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                raise
        phase.update(returncode=code, end_offset_s=time.monotonic()-start)
        if code:
            raise SystemExit(code)
        if time.monotonic() >= deadline:
            raise TimeoutError("Shared collection/readback deadline reached")
finally:
    receipt.update(end_utc=datetime.now(timezone.utc).isoformat(), elapsed_s=time.monotonic()-start)
    (evidence / "wall_clock.json").write_text(json.dumps(receipt, indent=2)+"\n")
