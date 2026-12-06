"""Submit the single owner-authorized R2a LaunchAgent after read-only preflight."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from experiment import ART, ROOT, parent, require, verify

if __name__ == "__main__":
    seal = sys.argv[1]
    verify(seal)
    require(not ART.exists(), "occupied output")
    parent.launch_job(
        ART.with_name("r2a-launch-v1"),
        "org.footballrl.r2a-retention-v1",
        [
            "/usr/bin/caffeinate",
            "-i",
            str(parent.PYTHON),
            "-IB",
            str(HERE / "supervise.py"),
            seal,
        ],
        10800,
        seal,
    )
