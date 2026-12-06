"""Authenticate a published evidence index in Git without importing its study runners."""

import json
from pathlib import PurePosixPath
import re
import subprocess

from .protocol import digest


def blob(checkout, pin, path):
    if not re.fullmatch(r"[0-9a-f]{40}", pin):
        raise ValueError("Expected a full commit")
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{pin}:{path}"], cwd=checkout
    )


def verify_index(index, checkout):
    receipts = []
    for record in json.loads(index.read_bytes()):
        pin, source = record["checkout"], record["source"]
        for rev in (pin, source):
            if not re.fullmatch(r"[0-9a-f]{40}", rev):
                raise ValueError("Expected a full commit")
            subprocess.run(
                ["git", "cat-file", "-e", f"{rev}^{{commit}}"], cwd=checkout, check=True
            )
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", source, pin],
            cwd=checkout,
            check=True,
        )
        checks = [(pin, path, expected) for path, expected in record["files"].items()]
        if "source_hash_map" in record:
            path, key = record["source_hash_map"]
            sealed = json.loads(blob(checkout, source, path))[key]
            checks.extend((source, name, expected) for name, expected in sealed.items())
        if "checksum_file" in record:
            path = PurePosixPath(record["checksum_file"])
            for line in blob(checkout, pin, str(path)).decode().splitlines():
                expected, name = line.split(maxsplit=1)
                checks.append((pin, str(path.parent / name), expected))
        for rev, path, expected in checks:
            if digest(blob(checkout, rev, path)) != expected:
                raise ValueError(f"{rev}:{path} differs from the published digest")
        receipts.append(
            dict(
                study=record["study"],
                status=record["status"],
                checkout=pin,
                verified_hashes=len(checks),
            )
        )
    return receipts


def offline_inventory():
    """Portable R5 inventory interface using the integrated, read-only M4 auditor."""
    from ..offline_data import ROOT
    from ..qa.m4_inventory import audit
    from .protocol import file_digest

    audit()
    root = ROOT / "results/m4_dataset"
    path = root / "inventory.json"
    inventory = json.loads(path.read_bytes())
    return dict(
        inventory=file_digest(path),
        exclusions=len(inventory["ids"]),
        plan=file_digest(root / "plan.json"),
        members=25,
        episodes=300,
    )
