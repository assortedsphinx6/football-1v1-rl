"""Time one sealed invocation and sample file sizes without opening evaluation rows."""
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time

out = Path(__file__).resolve().parent
root = out.parents[2]
raw = root/"artifacts/d1-temperature-v1"
assert not raw.exists() and (out/"preflight.json").is_file()
argv = [sys.executable, "-IB", str(out.parent/"gate_d1/run.py"), "--released-six-cells"]
monitor = out/"resource_samples.csv"
with monitor.open("x", buffering=1) as samples, (out/"console.txt").open("x") as log:
    samples.write("elapsed_seconds,artifact_bytes,free_bytes\n")
    start = time.monotonic()
    with subprocess.Popen(argv,cwd=root,stdout=log,stderr=subprocess.STDOUT) as process:
        while True:
            size = sum(p.stat().st_size for p in raw.rglob("*") if p.is_file())
            free = shutil.disk_usage(root).free
            samples.write(f"{time.monotonic()-start:.3f},{size},{free}\n")
            try:
                code = process.wait(timeout=15)
                break
            except subprocess.TimeoutExpired:
                pass
    end = time.monotonic()
    size = sum(p.stat().st_size for p in raw.rglob("*") if p.is_file())
    samples.write(f"{end-start:.3f},{size},{shutil.disk_usage(root).free}\n")
usage = resource.getrusage(resource.RUSAGE_CHILDREN)
with (out/"invocation.json").open("x") as f:
    json.dump(dict(argv=argv,exit_code=code,elapsed_s=end-start,artifact_bytes=size,
                   user_cpu_s=usage.ru_utime,system_cpu_s=usage.ru_stime,macos_child_maxrss_bytes=usage.ru_maxrss,
                   matplotlib_cache=os.environ.get("MPLCONFIGDIR")),f,indent=2)
    f.write("\n")
sys.exit(code)
