"""Local workstation acceptance test in a disposable, independent scheduler and Git repo."""

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


def test_host_entry():
    with TemporaryDirectory() as path:
        root = Path(path)
        job = root / "football-1v1-rl-r4"
        job.mkdir()
        q = root / "football-1v1-rl-r6/results/wave2_qa/schedule.py"
        q.parent.mkdir(parents=True)
        shutil.copyfile(Path(__file__).with_name("schedule.py"), q)
        script = job / "fixture.py"
        script.write_text(
            "import torch, pathlib\nassert torch.get_num_threads()==torch.get_num_interop_threads()==1\npathlib.Path('receipt').write_text('no numerical work')\n"
        )

        def invoke(*args, success=True):
            ret = subprocess.run(
                [sys.executable, q, *args], capture_output=True, text=True
            )
            assert (ret.returncode == 0) == success, ret.stderr
            return ret.stdout

        def git(*args):
            return subprocess.check_output(["git", *args], cwd=job, text=True).strip()

        git("init", "-q")
        git("add", "fixture.py")
        git(
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@localhost",
            "commit",
            "-qm",
            "fixture",
        )
        base = root / "coordination/wave2"
        (base / "scheduler/events").mkdir(parents=True)
        (base / "reservations").mkdir()
        invoke("init")
        now = datetime.now(timezone.utc)
        invoke(
            "window",
            "short",
            now.isoformat(),
            (now + timedelta(seconds=300)).isoformat(),
            "synthetic",
        )
        files = {"fixture.py": hashlib.sha256(script.read_bytes()).hexdigest()}
        r = dict(
            schema="football-wave2-reservation/v1",
            status="registered",
            job="r4-cross",
            checkout=job.name,
            source_commit=git("rev-parse", "HEAD"),
            threads=1,
            cap_s=90,
            min_ram_bytes=1,
            min_disk_bytes=1,
            runner="fixture.py",
            config="fixture.py",
            allowlist="fixture.py",
            registration="fixture.py",
            files=files,
            checkpoints={},
            physical_ids={},
            rng_domains={},
            pairing={},
            policy_rng="disabled",
            shot_rng="disabled",
            cells={"fixture": {"steps": 0}},
            receipt_path="receipt",
        )
        record = base / "reservations/r4-cross.registered.json"
        record.write_text(json.dumps(r))
        g = dict(
            job=r["job"],
            args=[],
            files=files,
            runner=r["runner"],
            registration=r["registration"],
            reviewed_reservation=r,
            cap_s=90,
            foreground_cpu_only=True,
            owner_release="manufactured",
            reservation=record.name,
            reservation_sha256=hashlib.sha256(record.read_bytes()).hexdigest(),
            commit=r["source_commit"],
        )
        gp = root / "grant.json"
        gp.write_text(json.dumps(g))
        invoke("run", "r4-cross", success=False)
        invoke("grant", str(gp))
        invoke("run", "r4-cross")
        invoke("run", "r4-cross", success=False)
        log = json.loads(invoke("status"))
        assert [e["kind"] for e in log[-3:]] == ["acquire", "enter", "release"]
        assert log[-1]["exit_code"] == 0 and log[-1]["elapsed_s"] > 0
        assert (job / "receipt").read_text() == "no numerical work"
        print(
            "Fixture passed: missing grant rejected, real worker entry, one Torch thread, release, second launch rejected."
        )


if __name__ == "__main__":
    test_host_entry()
