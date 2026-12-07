"""Read-only preliminary collision check. A clean result issues no reservation."""

import argparse
import json
from pathlib import Path
import re
import subprocess

from football_rl.research.protocol import canonical, digest, integer
from football_rl.research.reservations import PROTECTED, RESERVED_SEEDS
from football_rl.research.evidence import blob


def integers(obj):
    if type(obj) is int:
        yield obj, obj + 1
    if isinstance(obj, dict):
        for value in obj.values():
            yield from integers(value)
    if isinstance(obj, list):
        if len(obj) == 2 and all(type(n) is int for n in obj) and obj[1] > obj[0]:
            yield tuple(obj)
        for value in obj:
            yield from integers(value)


def review(repository, proposal, local_reservations):
    proposed = json.loads(proposal.read_bytes())
    if proposed["status"] != "proposal-only" or proposed["owner_release"] is not None:
        raise ValueError("Expected an unissued candidate")
    spans = []
    for host, banks in proposed["hosts"].items():
        for role in ("physical", "rng"):
            groups = banks[role]
            for name, (a, b) in groups.items():
                integer(a)
                integer(b, a + 1)
                if any(max(a, lo) < min(b, hi) for lo, hi, _ in spans):
                    raise ValueError("Overlapping candidate intervals")
                spans.append((a, b, f"{host}/{role}/{name}"))
    inputs = {}
    hits = []

    def compare(label, ranges):
        for x, y in ranges:
            for a, b, who in spans:
                if max(a, x) < min(b, y):
                    hits.append([label, who, x, y])

    def inspect(label, raw):
        inputs[label] = digest(raw)
        compare(label, integers(json.loads(raw)))

    compare(
        "protected",
        [(r.start, r.stop) for r in PROTECTED] + [(n, n + 1) for n in RESERVED_SEEDS],
    )
    baseline = "869b892b5d899cfd1c017a08e38fdb2bc75be09c"
    index = json.loads(blob(repository, baseline, "docs/research/continuation.json"))
    for study in index:
        for path, expected in study["files"].items():
            if not path.endswith(".json") or not re.search(
                r"(allocat|namespace|registration|registered|prepared|/seal\.json)",
                path,
            ):
                continue
            key = study["checkout"] + ":" + path
            raw = blob(repository, study["checkout"], path)
            if digest(raw) != expected:
                raise ValueError(key)
            inspect(key, raw)
    inspect(
        "wave2-neighborhoods",
        blob(repository, baseline, "results/wave2_integration/namespaces.json"),
    )
    for item in sorted(local_reservations.rglob("*.json")):
        inspect("local/" + str(item.relative_to(local_reservations)), item.read_bytes())
    return dict(
        status="preliminary-only",
        reservations_issued=0,
        proposal_sha256=digest(proposal.read_bytes()),
        interval_count=len(spans),
        sources=inputs,
        overlaps=hits,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proposal", type=Path)
    parser.add_argument("local_reservations", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            review(Path.cwd(), args.proposal, args.local_reservations),
            indent=2,
            sort_keys=True,
        )
    )
