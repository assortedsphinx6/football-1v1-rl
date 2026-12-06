"""R7 operator entry point. Publish a reviewed one-shot reservation; never dispatch."""

import argparse
import fcntl
import json
import os
import re
import subprocess
from pathlib import Path

from football_rl.research.lifecycle import write_new
from football_rl.research.protocol import (
    canonical,
    digest,
    file_digest,
    integer,
    safe_path,
)
from football_rl.research.reservations import PROTECTED, RESERVED_SEEDS


def read(path):
    return json.loads(path.read_bytes())


def spans(record):
    return [
        tuple(pair)
        for key in ("physical_ids", "rng_domains")
        for pair in record[key].values()
    ]


def validate(record, root, custody, hold):
    if (
        record["schema"] != "football-wave2-reservation/v1"
        or record["status"] != "registered"
        or record["job"] != hold["job"]
        or not hold["cap_s"]
    ):
        raise ValueError("Unexpected job, window or status")
    if root.resolve() != root or record["checkout"] != root.name:
        raise ValueError("Checkout mismatch")
    git = lambda *args: subprocess.check_output(["git", *args], cwd=root)
    if (
        git("rev-parse", "--show-toplevel").decode().strip() != str(root)
        or git("rev-parse", "HEAD").decode().strip() != record["source_commit"]
        or git("status", "--porcelain", "--untracked-files=no")
    ):
        raise ValueError("Dirty or incorrect source")
    for role in ("registration", "config", "runner", "allowlist"):
        if record[role] not in record["files"]:
            raise ValueError(f"Missing sealed {role}")
    for name, sha in record["files"].items():
        if (
            file_digest(safe_path(root, name)) != sha
            or digest(git("show", "HEAD:" + name)) != sha
        ):
            raise ValueError(f"Unbound Git or checkout input {name}")
    if set(custody) != set(record["checkpoints"]):
        raise ValueError("Incomplete checkpoint custody map")
    for name, path in custody.items():
        if file_digest(path) != record["checkpoints"][name]:
            raise ValueError(f"Wrong checkpoint: {name}")
    if safe_path(root, record["receipt_path"]).exists():
        raise ValueError("Receipt already exists")
    for key in ("cap_s", "min_ram_bytes", "min_disk_bytes", "threads"):
        integer(record[key], 1)
    if record["threads"] != 1 or record["cap_s"] > hold["cap_s"]:
        raise ValueError("Unreleased resource envelope")
    if not record["cells"] or not record["pairing"]:
        raise ValueError("Missing cells or pairing rules")
    for rule in [record["policy_rng"], record["shot_rng"], *record["pairing"].values()]:
        if not isinstance(rule, str) or not rule.strip():
            raise ValueError("Missing explicit pairing or RNG rule")
    for limits in record["cells"].values():
        if not isinstance(limits, dict) or not limits:
            raise ValueError("Missing counters")
        for value in limits.values():
            integer(value)
    if not record["physical_ids"] and not hold.get("replay_from"):
        raise ValueError("No physical allocation")
    for field in ("physical_ids", "rng_domains"):
        for name, (lo, hi) in record[field].items():
            integer(lo)
            integer(hi, lo + 1)
            if name not in hold[field] or not (
                hold[field][name][0] <= lo < hi <= hold[field][name][1]
            ):
                raise ValueError(f"{name} outside reviewed {field}")


def verify_replay(record, root, registry, producer_job):
    parent_path = registry / (producer_job + ".registered.json")
    parent = read(parent_path)
    binding = record["prefix_replay"]
    if (
        binding["reservation_sha256"] != file_digest(parent_path)
        or binding["manifest_sha256"]
        not in (
            record["files"].get(binding["manifest"]),
            record["checkpoints"].get(binding["manifest"]),
        )
        or not re.fullmatch("[0-9a-f]{64}", binding["manifest_sha256"])
        or binding["physical_ids"] != parent["physical_ids"]["prefix"]
        or record["physical_ids"]
    ):
        raise ValueError("Unauthenticated dependent prefix replay")
    # Validate the actual producer's completed inventory, even if a consumer
    # mirrored the file in a different checkout. The producer digest is conveyed
    # independently by its reviewer before R7 issues this dependent reservation.
    producer_root = safe_path(root.parent, parent["checkout"])
    receipt_path = safe_path(producer_root, parent["receipt_path"])
    receipt = read(receipt_path)
    native_name = "raw/shared-prefix-manifest.json"
    native_path = safe_path(receipt_path.parent, native_name)
    if (
        file_digest(receipt_path) != binding["producer_receipt_sha256"]
        or receipt["job"] != producer_job
        or (receipt_path.parent / "failure.json").exists()
        or receipt["files"][native_name] != binding["manifest_sha256"]
        or file_digest(native_path) != binding["manifest_sha256"]
    ):
        raise ValueError("Prefix manifest does not match completed producer custody")
    manifest = read(native_path)
    starts = range(*binding["physical_ids"])
    rows = manifest["prefixes"]
    if (
        manifest["source_commit"] != parent["source_commit"]
        or manifest["reservation_sha256"] != binding["reservation_sha256"]
        or len(rows) != 64
        or len({row["sid"] for row in rows}) != 64
    ):
        raise ValueError("Wrong producer or prefix set")
    for row in rows:
        unsigned = {k: v for k, v in row.items() if k != "record_sha256"}
        if (
            row["sid"] not in starts
            or digest(canonical(unsigned)) != row["record_sha256"]
            or digest(canonical(row["state"])) != row["state_sha256"]
        ):
            raise ValueError("Prefix outside producer allocation or broken record seal")


def register(record, custody, root, registry, hold):
    """All writers serialize validation and exclusive publication on this directory."""
    fd = os.open(registry, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        validate(record, root, custody, hold)
        if "replay_from" in hold:
            verify_replay(record, root, registry, hold["replay_from"])
        occupied = [(r.start, r.stop) for r in PROTECTED] + [
            (s, s + 1) for s in RESERVED_SEEDS
        ]
        for existing in registry.glob("*.registered.json"):
            occupied.extend(spans(read(existing)))
        for lo, hi in spans(record):
            if any(max(lo, a) < min(hi, b) for a, b in occupied):
                raise ValueError(
                    "Allocation overlaps a historical, spent or held interval"
                )
            occupied.append((lo, hi))
        target = registry / (hold["job"] + ".registered.json")
        write_new(target, record)
        os.fsync(fd)
        return file_digest(target)
    finally:
        os.close(fd)


def current_hold(job):
    directory = Path(__file__).resolve().parent
    holds = read(directory / "namespaces.json")["holds"] + [
        read(directory / "r5-ranking.json")
    ]
    hold = next(h for h in holds if h["job"] == job)
    for path in sorted(
        directory.glob(job + ".v*.json"), key=lambda p: int(p.stem.rsplit("v", 1)[1])
    ):
        revision = read(path)
        if "supersedes_role" in revision:
            hold["physical_ids"].pop(revision["supersedes_role"])
        for key in ("physical_ids", "rng_domains"):
            hold[key].update(revision.get(key, {}))
        if "cap_s" in revision:
            hold["cap_s"] = revision["cap_s"]
    return hold


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proposal", type=Path)
    parser.add_argument("expected_sha256", help="independently reviewed proposal bytes")
    parser.add_argument("custody", type=Path, help="local-only checkpoint path map")
    parser.add_argument("workspace", type=Path)
    args = parser.parse_args()
    raw = args.proposal.read_bytes()
    if digest(raw) != args.expected_sha256:
        parser.error("Reviewed proposal digest mismatch")
    record = json.loads(raw)
    hold = current_hold(record["job"])
    name = Path(record["checkout"]).name
    if not re.fullmatch(
        "football-1v1-rl-" + hold["package"].lower() + "(?:-wave2)?", name
    ):
        parser.error("Unexpected package path")
    print(
        register(
            record,
            read(args.custody),
            args.workspace.resolve() / name,
            args.workspace / "coordination/wave2/reservations",
            hold,
        )
    )
