"""One foreground entry point under the externally held R6 grant."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT.parent / "coordination/wave2"
sys.path[:0] = [str(ROOT / "src"), str(HERE)]


def hashfile(p):
    with p.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def save(p, x):
    with p.open("x") as f:
        json.dump(x, f, allow_nan=False, sort_keys=True)
        f.write("\n")


def verify(job):
    eventdir = BASE / "scheduler/events"
    events = [read(p) for p in sorted(eventdir.glob("*.json"))]
    live = {r["claim"] for r in events if r["kind"] == "acquire"} - {
        r["claim"] for r in events if r["kind"] == "release"
    }
    assert len(live) == 1
    claim = next(iter(live))
    enter = next(r for r in events if r["kind"] == "enter" and r["claim"] == claim)
    acquire = next(r for r in events if r["kind"] == "acquire" and r["claim"] == claim)
    assert (
        enter["job"] == job
        and enter["worker"][0] == os.getpid()
        and acquire["owner"][0] == os.getppid()
    )
    record = BASE / "reservations" / (job + ".registered.json")
    grant = acquire["grant"]
    assert (
        hashfile(record) == grant["reservation_sha256"]
        and read(record) == grant["reviewed_reservation"]
    )
    assert (
        grant["args"] == [job]
        and time.time() < acquire["end_unix"]
        and not sys.flags.optimize
    )
    return read(record), claim


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("job", choices=("r2-prefit", "r2-ppo", "joint-ranking"))
    job = cli.parse_args().job
    reg, claim = verify(job)
    import torch

    assert torch.get_num_threads() == torch.get_num_interop_threads() == 1
    cfg = read(ROOT / reg["config"])
    receipt = ROOT / reg["receipt_path"]
    folder = receipt.parent
    folder.mkdir(exist_ok=False, parents=True)
    started = time.monotonic()
    save(
        folder / "entry.json",
        dict(
            pid=os.getpid(),
            claim=claim,
            source=reg["source_commit"],
            registration_sha256=hashfile(
                BASE / "reservations" / (job + ".registered.json")
            ),
            argv=sys.argv,
        ),
    )
    try:
        if job == "r2-prefit":
            from prefit import run
        elif job == "r2-ppo":
            from ppo import run
        else:
            from ranking import run
        run(folder / "raw", cfg)
        raw = folder / "raw"
        if job == "r2-prefit":
            from prefit_readback import analyze

            save(folder / "effects.json", analyze(raw, cfg))
        elif job == "joint-ranking":
            from rank_readback import analyze

            save(folder / "effects.json", analyze(raw, cfg))
        files = {
            str(p.relative_to(folder)): hashfile(p)
            for p in sorted(folder.rglob("*"))
            if p.is_file()
        }
        save(
            receipt,
            dict(
                job=job,
                claim=claim,
                files=files,
                elapsed_s=time.monotonic() - started,
                peak_rss_native=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
        )
    except BaseException as exc:
        save(
            folder / "failure.json",
            dict(error=repr(exc), elapsed_s=time.monotonic() - started),
        )
        raise


if __name__ == "__main__":
    main()
