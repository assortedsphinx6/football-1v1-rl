"""Read original manufactured outputs in place; never construct an environment or call fit."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path

from football_rl.research.final_contract import Artifact
from football_rl.research.protocol import file_digest
from .resources import verify_receipt, publish
from .claims import require


def replay(
    root,
    path,
    receipt_sha,
    registration_path,
    registration_sha,
    source_usage,
    factory=None,
):
    root = Path(root).resolve(strict=True)
    receipt = Artifact(path, receipt_sha)
    reg = Artifact(registration_path, registration_sha)
    row = json.loads(receipt.verified_path(root).read_bytes())
    require(
        json.loads(reg.verified_path(root).read_bytes())["scope"] == "manufactured",
        "manufactured input only",
    )

    def ref(path):
        return asdict(Artifact(path, file_digest(root / path)))

    folder = receipt.verified_path(root).parent
    capsule = {
        k: row[k]
        for k in (
            "cell",
            "claim_id",
            "release_sha256",
            "status",
            "host_id",
            "registration_sha256",
            "resources",
        )
    }
    capsule.update(
        receipt_sha256=receipt.sha256,
        usage=ref(source_usage),
        native_files={
            p.name: file_digest(p)
            for p in folder.iterdir()
            if p.is_file() and p.name != "receipt.json"
        },
    )
    if factory:
        capsule["factory_events"] = ref(factory)
    # Manufactured fixtures have no external clock. This binding authenticates
    # native counters, artifacts and byte totals, not physical host wall time.
    capsule["clock_basis"] = "manufactured producer timer; no external numerical worker"
    sup = publish(root, "fixture-supervision", capsule)
    os.environ.update(
        F1_CUSTODY_ROOT=str(root),
        F1_SUPERVISOR_PATH=sup.path,
        F1_SUPERVISOR_SHA256=sup.sha256,
    )
    qa = verify_receipt(receipt, reg)
    return {
        k: asdict(v)
        for k, v in dict(
            receipt=receipt, registration=reg, supervisor=sup, qa=qa
        ).items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "root",
        "path",
        "receipt_sha",
        "registration_path",
        "registration_sha",
        "source_usage",
    ):
        parser.add_argument(arg)
    parser.add_argument("--factory")
    print(json.dumps(replay(**vars(parser.parse_args())), indent=2))
