"""Independently replay fit-row RNG, audit saved optimizers, paired controls and journals."""

import json
from collections import Counter
import hashlib
from pathlib import Path
import numpy as np
import torch
from core import *
from fit import check_controls
from readback import summarize, read_journal


def verify():
    cfg = json.loads((RES / "config.json").read_bytes())
    d = inputs()
    r = json.loads((OUT / "receipt.json").read_bytes())
    for p, h in r["files"].items():
        require(file_hash(OUT / p) == h, "artifact authentication " + p)
    fs = json.loads((OUT / "fitset.json").read_bytes())
    require(set(fs["guards"].values()) == {0}, "offline simulator guards")
    specs = json.loads((RES / "allowlist.json").read_bytes())[: len(fs["fits"])]
    cache = {}
    for spec, f in zip(specs, fs["fits"], strict=True):
        require(all(spec[k] == f[k] for k in spec), "actor allocation")
        isolated = spec["arm"] in ("phase", "episode")
        for key, arm, seed in [
            ("actor_hash", spec["arm"], spec["extra"] if isolated else spec["row"]),
            (
                "native_hash",
                "native" if isolated and spec["method"] == "iql" else spec["arm"],
                spec["extra"] if isolated and spec["method"] == "bc" else spec["row"],
            ),
        ]:
            ck = (arm, seed)
            if ck not in cache:
                sampler = Sampler(d, arm)
                rng = np.random.default_rng(seed)
                h = hashlib.sha256()
                for _ in range(5000):
                    idx = sampler.draw(rng)
                    if np.any(d["split"][idx]):
                        raise ValueError("validation leak")
                    h.update(idx.astype("<i8").tobytes())
                cache[ck] = h.hexdigest()
            require(cache[ck] == f[key], "row stream readback")
        cp = OUT / spec["id"] / "checkpoint.pt"
        require(file_hash(cp) == f["sha"], "checkpoint bytes")
        blob = torch.load(cp, map_location="cpu", weights_only=True)
        for k, v in blob["optimizers"].items():
            require(
                {int(t["step"]) for t in v["state"].values()} == {5000}, "Adam counters"
            )
        m = model_for(spec)
        m.load_state_dict(blob["state"])
        require(ol.tensor_hash(m) == f["model"], "model tensor digest")
    check_controls(fs["fits"])
    records = list(read_journal(OUT / "assessment.jsonl"))
    require(
        summarize(specs, records, cfg)
        == json.loads((OUT / "results.json").read_bytes()),
        "derived contrasts",
    )
    require(
        r["eval_encounters"] == len(records)
        and r["eval_steps"] == sum(v["steps"] for v in records),
        "terminal ledger",
    )
    print(
        f"Verified {len(specs)} checkpoints, {len(cache)} distinct sampler streams and {len(records)} assigned assessments."
    )


if __name__ == "__main__":
    verify()
