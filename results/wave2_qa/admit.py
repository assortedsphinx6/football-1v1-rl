"""Record R6's reviewed invocation. Registration alone cannot dispatch a job."""

import argparse
from pathlib import Path

import schedule as q


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=q.PRIORITY)
    parser.add_argument("--r7-sha", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--runner", required=True)
    parser.add_argument("--cap", required=True, type=int)
    parser.add_argument("--release", required=True)
    parser.add_argument("--custody", type=Path)
    args, native = parser.parse_known_args()
    q.require(not native or native[0] == "--", "separate native argv with --")
    filename = args.job + ".registered.json"
    path = q.safe_file(q.BASE / "reservations", filename)
    q.require(q.digest(path.read_bytes()) == args.r7_sha, "incorrect R7 pin")
    record = q.read(path)
    if record["checkpoints"]:
        q.require(args.custody is not None, "missing checkpoint custody")
        custody = q.read(args.custody)
        q.require(custody.keys() == record["checkpoints"].keys(), "custody keys")
        for name, expected in record["checkpoints"].items():
            q.require(
                q.digest(Path(custody[name]).read_bytes()) == expected,
                "custody digest " + name,
            )
    q.grant(
        dict(
            job=args.job,
            commit=args.commit,
            runner=args.runner,
            args=native[1:],
            cap_s=args.cap,
            owner_release=args.release,
            foreground_cpu_only=True,
            registration=record["registration"],
            files=record["files"],
            reviewed_reservation=record,
            reservation=filename,
            reservation_sha256=args.r7_sha,
        )
    )


if __name__ == "__main__":
    main()
