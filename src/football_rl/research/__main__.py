"""Read-only command line for planning and authenticated readback."""

import argparse
import json
from pathlib import Path

from .lifecycle import readback
from .protocol import Plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("manifest", type=Path)
    verify = commands.add_parser("readback")
    verify.add_argument("directory", type=Path)
    verify.add_argument("--receipt-sha256", required=True)
    verify.add_argument("--release-sha256", required=True)
    args = parser.parse_args()
    if args.operation == "plan":
        print(Plan.from_dict(json.loads(args.manifest.read_bytes())).seal)
    else:
        print(
            json.dumps(
                readback(args.directory, args.receipt_sha256, args.release_sha256),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
