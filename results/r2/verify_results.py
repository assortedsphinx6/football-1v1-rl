"""Read published R2a evidence without constructing a learner or resetting a simulator."""

import hashlib
import gzip
import json
from pathlib import Path, PurePosixPath
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from readback import reconcile


def main():
    out = HERE / "empirical"
    result = json.loads((out / "reconciled.json").read_bytes())
    assert (
        (out / "reconciled.json")
        .read_bytes()
        .startswith(
            gzip.decompress((out / "unpublished_receipt.partial.gz").read_bytes())
        )
    )
    reg = json.loads((HERE / "registration.json").read_bytes())
    for name, digest in reg["files"].items():
        assert (
            hashlib.sha256((HERE.parents[1] / name).read_bytes()).hexdigest() == digest
        ), name
    with TemporaryDirectory() as folder, ZipFile(out / "native_cells.zip") as archive:
        base = Path(folder)
        assert sorted(result["raw_files"]) == sorted(archive.namelist())
        for name, digest in result["raw_files"].items():
            relative = PurePosixPath(name)
            assert not relative.is_absolute() and ".." not in relative.parts
            data = archive.read(name)
            assert hashlib.sha256(data).hexdigest() == digest, name
            dest = base / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        assert reconcile(base, reg) == result
        # Direct independent terminal screen from counts, with no bootstrap or cell report.
        numerators = []
        for pair in reg["pairs"]:
            endpoints = []
            for arm in ("ordinary", "freeze"):
                rows = [
                    json.loads(line)
                    for line in (base / str(pair["seed"]) / arm / "102400-fresh.jsonl")
                    .read_bytes()
                    .splitlines()
                ]
                assert len(rows) == 100
                endpoints.append(
                    [
                        sum(row[2] == "interception" for row in rows),
                        sum(row[2] != "goal" for row in rows),
                    ]
                )
            numerators.append([b - a for a, b in zip(*endpoints)])
        passed = (
            sum(x for x, y in numerators) >= 15
            and sum(x > 0 for x, y in numerators) >= 2
            and sum(y for x, y in numerators) >= -6
        )
        assert passed == result["pass_screen"]
    print(
        json.dumps(
            dict(
                raw_files=len(result["raw_files"]),
                pairs=numerators,
                pass_screen=passed,
                totals=result["totals"],
            )
        )
    )


if __name__ == "__main__":
    main()
