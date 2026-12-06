"""Static verification of the complete compact evidence against the raw run."""

import csv
from pathlib import Path
import hashlib
import gzip
import json
import zipfile
import torch

root = Path.cwd()
raw = root / "artifacts/r5a-v1"
res = root / "results/r5a"
read = lambda p: json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    expected = read(raw / "files.json")
    for key, sha in expected.items():
        assert digest(raw / key) == sha
    archived = raw.with_name("r5a-v1-evidence.zip")
    with zipfile.ZipFile(archived) as z:
        for p in raw.rglob("*"):
            if p.is_file():
                assert z.read(p.relative_to(root).as_posix()) == p.read_bytes()
    for key in (
        "fits.json",
        "summary.json",
        "timing.json",
        "frozen.json",
        "files.json",
        "launch.json",
        "dataset_pair_receipt.json",
        "manifest-1500.json",
        "manifest-300.json",
    ):
        assert digest(raw / key) == digest(res / key)
    for src, dst in [
        ("collection/encounters.jsonl", "collection.jsonl.gz"),
        ("evaluation.jsonl", "evaluation.jsonl.gz"),
    ]:
        assert (raw / src).read_bytes() == gzip.decompress((res / dst).read_bytes())
    with (res / "endpoints.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 24 and sum(int(r["episodes"]) for r in rows) == 3600
    fits = read(res / "fits.json")
    assert len(fits["fits"]) == 12 and not any(fits["calls"].values())
    assert sum(sum(s["adam"].values()) for s in fits["fits"]) == 120000
    for spec in fits["fits"]:
        ckpt = raw / f"{spec['size']}-{spec['seed']}-{spec['method']}" / "checkpoint.pt"
        optimizers = torch.load(ckpt, map_location="cpu", weights_only=True)[
            "optimizers"
        ]
        assert optimizers.keys() == spec["adam"].keys()
        for key, optimizer in optimizers.items():
            assert {int(v["step"]) for v in optimizer["state"].values()} == {
                spec["adam"][key]
            }
    for i in range(0, 12, 2):
        a, b = fits["fits"][i : i + 2]
        assert a["size"] == b["size"] and a["seed"] == b["seed"]
        assert (
            a["row_sha256"] == b["row_sha256"]
            and a["initial_actor"] == b["initial_actor"]
        )
    print(
        "Verified complete raw archive, compact files, 12 fit receipts, 120000 Adam steps and 3600 assessments."
    )


if __name__ == "__main__":
    main()
