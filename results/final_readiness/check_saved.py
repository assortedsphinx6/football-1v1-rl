"""Verify the retained eight native receipts with no simulator or optimizer work."""

from pathlib import Path
import json
import os
from dataclasses import asdict
from football_rl.research.final_contract import Artifact
from .resources import read, verify_receipt
from .claims import require


def check(checkout):
    catalogue = json.loads(
        Path(__file__).with_name("producer-readbacks.json").read_bytes()
    )
    for case, v in catalogue.items():
        root = Path(checkout) / v["local_root"]
        supervisor = Artifact(**v["supervisor"])
        doc = read(supervisor, root)
        require(
            doc["usage"] == v["original_usage"]
            and doc.get("factory_events") == v["factory_events"],
            "substituted external journal",
        )
        os.environ.update(
            F1_CUSTODY_ROOT=str(root),
            F1_SUPERVISOR_PATH=supervisor.path,
            F1_SUPERVISOR_SHA256=supervisor.sha256,
        )
        result = verify_receipt(Artifact(**v["receipt"]), Artifact(**v["registration"]))
        require(asdict(result) == v["qa"], "independent receipt differs")
        print(case, v["status"], result.sha256)


if __name__ == "__main__":
    check(Path(__file__).resolve().parents[2])
