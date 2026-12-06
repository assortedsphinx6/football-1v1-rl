"""Reconcile accepted offline endpoints from pinned Git objects and local custody."""

import gzip
import hashlib
import json
from pathlib import Path
import subprocess
from collections import defaultdict
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
PIN = "fe0be03d14a0b0831a2f8ad8d194cfcfdde5a600"
RAW = ROOT.parent / "football-1v1-rl-r5/artifacts/r5a-v1"


def blob(name):
    return subprocess.check_output(
        ["git", "show", PIN + ":results/r5a/" + name], cwd=ROOT
    )


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    fits = json.loads(blob("fits.json"))
    summary = json.loads(blob("summary.json"))
    assert fits["calls"] == dict.fromkeys(
        [
            "FootballEnv.__init__",
            "FootballEnv.reset",
            "FootballEnv.step",
            "Scenario.from_id",
        ],
        0,
    )
    files = json.loads(blob("files.json"))
    for path, expected in files.items():
        assert sha((RAW / path).read_bytes()) == expected
    seconds = defaultdict(list)
    for f in fits["fits"]:
        n, s, m = f["size"], f["seed"], f["method"]
        ck = RAW / f"{n}-{s}-{m}/checkpoint.pt"
        assert sha(ck.read_bytes()) == f["checkpoint"]
        assert (
            sha((RAW / str(n) / "manifest.json").read_bytes()) == f["dataset_manifest"]
        )
        assert f["updates"] == 5000 and f["rows_per_update"] == 128
        opt = torch.load(ck, map_location="cpu", weights_only=True)["optimizers"]
        assert set(opt) == set(f["adam"])
        for k, o in opt.items():
            assert (
                {int(p["step"]) for p in o["state"].values()}
                == {f["adam"][k]}
                == {5000}
            )
        seconds[m].append(f["seconds"])
    records = [
        json.loads(line)
        for line in gzip.decompress(blob("evaluation.jsonl.gz")).splitlines()
    ]
    outcomes = defaultdict(dict)
    steps = 0
    for begin, end in zip(records[::2], records[1::2], strict=True):
        assert begin[:5] == end[:5] and begin[5] == "begin" and end[5] == "end"
        size, seed, method, sid, opp = begin[:5]
        panel = outcomes[size, seed, method, opp == "adaptive"]
        assert sid not in panel and 1 <= end[6] <= 160
        panel[sid] = end[7]
        steps += end[6]
    assert steps == summary["evaluation_steps"] and len(records) == 7200
    for adaptive, bank, n in [(False, "IID", 200), (True, "adaptive", 100)]:
        panels = [p for key, p in outcomes.items() if key[-1] == adaptive]
        assert (
            len(panels) == 12
            and len(panels[0]) == n
            and all(p.keys() == panels[0].keys() for p in panels)
        )
        effects = []
        for seed in range(1990300000, 1990300003):

            def rate(size, m):
                v = list(outcomes[size, seed, m, adaptive].values())
                return (
                    100
                    * sum(o in ("save", "miss", "interception") for o in v)
                    / (len(v) - v.count("truncated"))
                )

            effects.append(
                (rate(1500, "iql") - rate(300, "iql"))
                - (rate(1500, "bc") - rate(300, "bc"))
            )
        expected = summary["contrasts"][bank]["prevention"]["interaction"]
        np.testing.assert_allclose(effects, expected["per_seed"], rtol=0, atol=1e-12)
        assert abs(np.std(effects, ddof=1) - expected["seed_sd"]) < 1e-12
    print(
        json.dumps(
            dict(
                pin=PIN,
                files=len(files),
                fits=len(fits["fits"]),
                draws_per_fit=640000,
                fit_calls=fits["calls"],
                eval_encounters=len(records) // 2,
                eval_steps=steps,
                fit_seconds=seconds,
                paired_interaction={
                    b: summary["contrasts"][b]["prevention"]["interaction"]["per_seed"]
                    for b in ["IID", "adaptive"]
                },
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
