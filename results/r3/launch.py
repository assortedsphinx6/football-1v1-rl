"""One invocation with an external hard wall limit, including imports and ledger readback."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main(study, seal):
    assert study in ("a", "b") and len(seal) == 64
    base = Path("artifacts")
    base.mkdir(exist_ok=True)
    out = base / ("r3" + study)
    if os.path.lexists(out):
        raise FileExistsError(out)
    with (base / f"r3{study}_invocation.jsonl").open("x", buffering=1) as log:

        def record(**fields):
            log.write(
                json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(), **fields))
                + "\n"
            )

        start = time.monotonic()
        record(
            event="start",
            seal=seal,
            source=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
        )
        p = subprocess.Popen(
            [sys.executable, "-m", "results.r3.run", study, "--execute", seal],
            start_new_session=True,
        )
        try:
            code = p.wait(timeout=1800 - (time.monotonic() - start))
        except BaseException:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            record(event="stopped", elapsed=time.monotonic() - start)
            raise
        record(event="exit", status=code, elapsed=time.monotonic() - start)
        return code


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
