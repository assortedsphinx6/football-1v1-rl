"""Validate one completed raw namespace independently of its process, without using the simulator."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "src")]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def authenticate(folder, receipt_sha, registration_sha):
    receipt = folder / "receipt.json"
    assert sha(receipt) == receipt_sha
    data = json.loads(receipt.read_bytes())
    seen = {
        str(p.relative_to(folder)): sha(p)
        for p in folder.rglob("*")
        if p.is_file() and p != receipt
    }
    assert seen == data["files"]
    entry = json.loads((folder / "entry.json").read_bytes())
    assert (
        entry["claim"] == data["claim"]
        and entry["registration_sha256"] == registration_sha
    )
    job = data["job"]
    cfg = json.loads(
        (HERE / ("ppo_plan.json" if job == "r2-ppo" else job + ".json")).read_bytes()
    )
    raw = folder / "raw"
    if job == "r2-ppo":
        from ppo import reconcile

        info = reconcile(raw, cfg)
        assert json.loads((raw / "complete.json").read_bytes()) == info
    else:
        if job == "r2-prefit":
            from prefit_readback import analyze
        elif job == "joint-ranking":
            from rank_readback import analyze
        else:
            raise ValueError(job)
        info = analyze(raw, cfg)
        assert json.loads((folder / "effects.json").read_bytes()) == info
    return dict(
        job=job,
        source=entry["source"],
        claim=data["claim"],
        authenticated_files=len(seen),
        receipt_sha256=receipt_sha,
        registration_sha256=registration_sha,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("receipt_sha256")
    cli.add_argument("registration_sha256")
    a = cli.parse_args()
    print(
        json.dumps(
            authenticate(a.folder, a.receipt_sha256, a.registration_sha256), indent=2
        )
    )
