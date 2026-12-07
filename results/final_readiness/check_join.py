"""Read-only scientific source review on an exact joined checkout. Writes only QA artifacts."""

import argparse
from pathlib import Path
import json

from football_rl.research.final_contract import Artifact
from football_rl.research.protocol import file_digest
from .resources import verify_resources, publish, read


def check(root):
    root = Path(root).resolve(strict=True)
    plan = json.loads(Path(__file__).with_name("joined-host-a-plan.json").read_bytes())
    ref = publish(root, "joined-static-plan", plan)
    host_path = "results/final_readiness/host-a.json"
    host = Artifact(host_path, file_digest(root / host_path))
    qa = verify_resources(ref, host, checkout=str(root))
    doc = read(qa, root)
    if not (
        doc["snapshot_pass"]
        and doc["join_blockers"]
        and not doc["worker_granted"]
        and not doc["allocation_issued"]
    ):
        raise ValueError("Expected blocked historical resource review")
    return qa


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("joined_checkout")
    print(check(cli.parse_args().joined_checkout))
