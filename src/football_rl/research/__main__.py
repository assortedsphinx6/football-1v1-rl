"""Read-only command line for planning and authenticated readback."""

import argparse
import json
from pathlib import Path

from .evidence import offline_inventory, verify_index
from .lifecycle import readback
from .protocol import Plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("manifest", type=Path)
    final = commands.add_parser("final-design")
    final.add_argument("manifest", type=Path)
    verify = commands.add_parser("readback")
    verify.add_argument("directory", type=Path)
    verify.add_argument("--receipt-sha256", required=True)
    verify.add_argument("--release-sha256", required=True)
    evidence = commands.add_parser("evidence")
    evidence.add_argument("index", type=Path)
    commands.add_parser("offline-inventory")
    args = parser.parse_args()
    if args.operation == "plan":
        print(Plan.from_dict(json.loads(args.manifest.read_bytes())).seal)
    elif args.operation == "final-design":
        from .final_contract import inventory

        design = json.loads(args.manifest.read_bytes())
        calculated = inventory(design)
        if calculated != design["inventory"]:
            raise ValueError("Final design and inventory disagree")
        print(json.dumps(calculated, indent=2))
    elif args.operation == "offline-inventory":
        print(json.dumps(offline_inventory(), sort_keys=True))
    elif args.operation == "evidence":
        print(json.dumps(verify_index(args.index, Path.cwd()), indent=2))
    else:
        print(
            json.dumps(
                readback(args.directory, args.receipt_sha256, args.release_sha256),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
