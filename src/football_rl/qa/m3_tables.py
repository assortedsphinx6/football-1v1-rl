"""Read-only comparison of regenerated M3 tables with the authenticated archive."""
import argparse
import csv
from hashlib import sha256
from itertools import zip_longest
import math
from pathlib import Path


# Sorted UTF-8 filename, NUL, then binary SHA-256 of the original CSV bytes.
# Computed from integrated scientific commit 2752761.
ARCHIVE_SHA = {
    "m3_official": "983a7a5fb37a0e30c8d40e6f60b9d4e4cd0563a5682ec48d8d9154fbfef3bfca",
    "m3_final": "34edcd9fabd7c395c4ba2b7a7a9be94ae457eb2eefdc1a183dc2b4dafd517ff5",
}
# Only regenerated aggregate statistics and matched-scenario interval estimates.
# Entries give the first data row (1-based) and first statistic column (0-based).
STATISTICS = {
    "curves_mean_sd.csv": (2, 3),
    "paired_scenarios.csv": (2, 3),
    "seed_summary.csv": (4, 1),
    "seed_outcomes.csv": (4, 2),
}


def comparison_options():
    parser = argparse.ArgumentParser(description=(
        "Recompute and compare committed tables. No simulator or training run."
    ))
    parser.add_argument("--private", action="store_true",
                        help="also require the original private artifacts and checkpoint checks")
    parser.add_argument("--numerical", action="store_true",
                        help="report roundoff in derived statistics using absolute error <= 1e-12")
    if not __debug__:
        parser.error("verification requires Python without -O")
    return parser.parse_args()


def compare_csv(path, original, numerical):
    first_row, first_col = STATISTICS.get(path.name, (math.inf, math.inf))
    differences, maximum = 0, 0.0
    with path.open(encoding="utf-8", newline="") as new, original.open(encoding="utf-8", newline="") as old:
        for row, (actual, expected) in enumerate(zip_longest(csv.reader(new), csv.reader(old)), 1):
            if actual == expected:
                continue
            if actual is None or expected is None or len(actual) != len(expected):
                raise ValueError(f"{path.name} row {row}: dimensions differ")
            for col, (a, b) in enumerate(zip(actual, expected)):
                if a == b:
                    continue
                if numerical and row >= first_row and col >= first_col:
                    # Notebook 03 uses atol=1e-12 for its paired-interval audit.
                    # Use that absolute floor alone, with no relative allowance.
                    error = abs(float(a) - float(b))
                    if error <= 1e-12:
                        maximum = max(maximum, error)
                        differences += 1
                        continue
                raise ValueError(f"{path.name} row {row}, column {col + 1}: {a!r} != {b!r}")
    return differences, maximum


def compare_tables(scratch, published, numerical):
    generated = sorted(Path(scratch).glob("*.csv"))
    archived = sorted(published.glob("*.csv"))
    digest = sha256()
    for path in archived:
        digest.update(path.name.encode() + b"\0")
        digest.update(sha256(path.read_bytes()).digest())
    if digest.hexdigest() != ARCHIVE_SHA[published.name]:
        raise ValueError(f"Archived CSV bytes differ in {published}")
    if [p.name for p in generated] != [p.name for p in archived]:
        raise ValueError(f"Derived table inventory differs in {published}")
    for path, original in zip(generated, archived):
        if numerical and path.name == "sac_s1_interceptions.csv":
            # Independent csv.DictReader join on the three authenticated endpoint
            # development ledgers. Preserve the five decimal event fields verbatim.
            # The producing pandas renderer's different CSV was authenticated above.
            expected = "fd2b8a9dff852f152936abfcb7f1e7668ddcf21b65e3f26c24fea99b8943e7b6"
            if sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError("SAC interception rows differ from the original ledger projection")
            print("15 SAC interception rows match the exact raw-ledger projection.")
            continue
        count, error = compare_csv(path, original, numerical)
        if count:
            print(f"{path.name}: {count} non-identical statistical fields, max abs error {error:.9g}")
    mode = "numerical comparison" if numerical else "exact field comparison"
    print(f"{len(archived)} {published.name} CSVs authenticated; {mode} passed.")
