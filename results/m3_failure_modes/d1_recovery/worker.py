"""Private seed-103 adapter. The original cell and evaluator execute in separate processes."""

import argparse
import os
from pathlib import Path
import runpy
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence import ART, ARMS, GATE, STEPS, read, require, save, sha, verify


class Journal:
    """Kernel-visible one-byte intent/completion records. One writer per stage."""

    def __init__(self, path, steps, resets, base=None):
        self.file = path.open("xb", buffering=0)
        self.steps = self.resets = 0
        self.step_limit, self.reset_limit, self.base = steps, resets, base

    def observe(self, cls):
        journal = self

        class Counted(cls):
            def reset(self, **kwargs):
                require(journal.resets < journal.reset_limit, "reset ceiling")
                if journal.base is not None:
                    require(
                        kwargs["options"]["scenario_id"] == journal.base + journal.resets, "eval ID"
                    )
                journal.file.write(b"R")
                result = super().reset(**kwargs)
                journal.file.write(b"r")
                journal.resets += 1
                return result

            def step(self, action):
                require(journal.steps < journal.step_limit, "step ceiling")
                journal.file.write(b"S")
                result = super().step(action)
                journal.file.write(b"t" if result[2] or result[3] else b"s")
                journal.steps += 1
                return result

        return Counted


def restricted_snapshot(path, bank, digest, arm, root=None):
    root = ART if root is None else root
    path = Path(path)
    require(arm in ARMS and bank in ("diagnostic", "fresh"), "arm/bank")
    allowed = [
        root / f"103-{arm}" / f"snapshot-{s}.pt"
        for s in (STEPS if bank == "diagnostic" else (40960,))
    ]
    require(path in allowed and path == path.resolve() and sha(path) == digest, "snapshot boundary")
    require(read(path.with_suffix(".json"))["sha256"] == digest, "snapshot metadata")
    return path


def main():
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--arm", choices=ARMS)
    group.add_argument("--snapshot", type=Path)
    ap.add_argument("--digest")
    ap.add_argument("--bank", choices=("diagnostic", "fresh"))
    args = ap.parse_args()
    launch = read(ART / "launch.json")
    verify(launch["seal"])
    job = read(ART / "identity.json")
    require(
        os.getpgrp() == job["pgid"]
        and job["pgid"] == job["pid"]
        and not any((ART / name).exists() for name in ("complete.json", "stopped.json")),
        "job identity",
    )
    arm = os.environ["D1_RECOVERY_ARM"]
    require(arm in ARMS, "arm")
    d = ART / f"103-{arm}"
    api = runpy.run_path(str(GATE / "run.py"))
    api["checked_sources"]()
    api["torch"].set_num_threads(1)
    api["torch"].set_num_interop_threads(1)
    if args.arm:
        require(
            args.arm == arm and not args.bank and not args.digest and os.getppid() == job["pid"],
            "worker parent",
        )
        save(ART / f"{arm}-identity.json", dict(pid=os.getpid(), pgid=os.getpgrp()))
        cell = api["cell"]
        # The native cell creates its arm directory exclusively; its meter lives one level above.
        globals_ = cell.__globals__
        globals_["ART"] = ART
        globals_["__file__"] = str(Path(__file__).resolve())
        journal = Journal(ART / f"{arm}-training.meter", 40960, 40961)
        globals_["ResearchEnv"] = journal.observe(globals_["ResearchEnv"])
        try:
            cell(read(api["CONFIG"]), 103, 39103, arm)
        finally:
            journal.file.close()
        save(d / "isolation-complete.json", dict(seed=103, arm=arm, steps=40960, updates=40448))
    else:
        require(os.getppid() == read(ART / f"{arm}-identity.json")["pid"], "evaluator parent")
        path = restricted_snapshot(args.snapshot, args.bank, args.digest, arm)
        evaluate = api["evaluate"]
        key = path.with_suffix("." + args.bank + ".meter")
        journal = Journal(key, 16000, 100, 950020000 if args.bank == "diagnostic" else 950021000)
        evaluate.__globals__["FootballEnv"] = journal.observe(api["FootballEnv"])
        try:
            evaluate(path, args.digest, args.bank)
        finally:
            journal.file.close()


if __name__ == "__main__":
    main()
