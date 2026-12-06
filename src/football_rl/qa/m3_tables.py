"""Shared read-only output handling for the two archived M3 verifiers."""
import argparse
import csv
from itertools import zip_longest
from pathlib import Path


def private_mode():
    parser = argparse.ArgumentParser(description=(
        "Recompute and compare committed tables. No simulator or training run."
    ))
    parser.add_argument("--private", action="store_true",
                        help="also require the original private artifacts and checkpoint checks")
    if not __debug__:
        parser.error("verification requires Python without -O")
    return parser.parse_args().private


def compare_tables(scratch, published):
    generated = sorted(Path(scratch).glob("*.csv"))
    if {p.name for p in generated} != {p.name for p in published.glob("*.csv")}:
        raise ValueError(f"Derived table inventory differs in {published}")
    for path in generated:
        with path.open(encoding="utf-8", newline="") as new, (published / path.name).open(
            encoding="utf-8", newline=""
        ) as original:
            for row, (actual, expected) in enumerate(zip_longest(csv.reader(new), csv.reader(original)), 1):
                if actual != expected:
                    raise ValueError(f"{path.name} row {row}: {actual!r} != {expected!r}")
    print(f"{len(generated)} committed CSV tables match every field in {published.name}.")
