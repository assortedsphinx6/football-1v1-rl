"""Read-only check of all recorded suffix endpoints, Q predictions and R7 counters."""

import json
import numpy as np
import torch
from rank import (
    TARGET,
    ROOT,
    RES,
    models,
    summarize,
    extraction_contrast,
    require,
    file_hash,
)


@torch.inference_mode()
def main():
    cfg = json.loads((RES / "rank_config.json").read_bytes())
    src = ROOT / cfg["manifest"]
    require(file_hash(src) == cfg["manifest_hash"], "source manifest")
    records = json.loads(src.read_bytes())["prefixes"]
    states = {r["sid"]: r for r in records}
    ledger = [
        json.loads(line) for line in (TARGET / "panel.jsonl").read_text().splitlines()
    ]
    require(
        len(ledger) == 64 and {r["sid"] for r in ledger} == set(states),
        "panel readback",
    )
    ms, _ = models()
    n = 0
    for r in ledger:
        row = states[r["sid"]]
        require(
            row["state_sha256"] == r["state_sha256"] and row["phase"] == r["phase"],
            "matched state",
        )
        s = torch.tensor(row["state"]["observation"], dtype=torch.float32).expand(4, -1)
        a = torch.tensor(r["commands"], dtype=torch.float32)
        require(set(r["q"]) == set(ms), "critic set")
        for k, m in ms.items():
            require(
                r["q"][k] == torch.minimum(*m.q_pair(m.targets, s, a)).tolist(),
                "critic score",
            )
        for c, detail in r["details"].items():
            for ret, (steps, out) in zip(r["returns"][c], detail, strict=True):
                require(
                    1 <= steps <= 160
                    and out in ("goal", "save", "interception", "miss", "truncated"),
                    "step/event",
                )
                expected = 0.99 ** (steps - 1) * (
                    -1 if out == "goal" else 0 if out == "truncated" else 1
                )
                require(abs(expected - ret) <= 1e-12, "sparse return")
                n += steps
    receipt = json.loads((TARGET / "receipt.json").read_bytes())
    prefix = sum(len(r["commands"]) for r in records)
    require(
        receipt["actual"]["eval_steps"] == prefix + n
        and receipt["actual"]["branch_restores"] == 512,
        "budget",
    )
    for p, h in receipt["file_hashes"].items():
        require(file_hash(TARGET / p) == h, "receipt " + p)
    require(
        summarize(ledger) == json.loads((TARGET / "statistics.json").read_bytes()),
        "discordances",
    )
    require(
        extraction_contrast(ledger)
        == json.loads((TARGET / "extraction.json").read_bytes()),
        "common continuation",
    )
    print(
        "Verified",
        len(ms),
        "IQL checkpoints,",
        prefix,
        "prefix steps,",
        n,
        "suffix steps",
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
