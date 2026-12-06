"""Independent archive and optimizer census for a completed local R6 allocation."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import torch


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def lines(p):
    return [json.loads(line) for line in p.read_bytes().splitlines()]


def audit(root):
    reg = root / "results/r6_compute/registration.json"
    spec = read(reg)
    art = root / "artifacts/r6-v2"
    entry = read(art / "entry.json")
    assert entry["seal"] == sha(reg)
    assert all(
        read(art / slot / "exit.json")["elapsed_s"] < spec["wall_s"]
        for slot in spec["devices"]
    )
    samples = lines(art / "samples.jsonl")
    assert samples and all(
        not s["competitors"]
        and s["ac"]
        and s["available"] >= spec["ram_floor"]
        and s["free"] >= spec["disk_min"]
        for s in samples
    )
    cells = {}
    probes = {}
    for slot, assignment in spec["devices"].items():
        folder = art / slot
        slot_read = read(folder / "readback.json")
        assert (
            slot_read["seal"] == sha(reg)
            and read(folder / "exit.json")["exit_code"] == 0
        )
        assert [r["algorithm"] for r in slot_read["runs"]] == assignment["order"]
        for r in slot_read["runs"]:
            name = r["algorithm"]
            path = folder / name
            rec = read(path / "receipt.json")
            assert r == {k: v for k, v in rec.items() if not k.endswith("_probe")}
            ledger = read(path / "ledger.json")
            assert (
                sha(path / "ledger.json") == r["ledger_sha256"]
                and sha(path / "checkpoint.zip") == r["checkpoint_sha256"]
            )
            starts = lines(path / "training_resets.jsonl")
            assert (
                [i for t, i in starts]
                == ledger["starts"]
                == np.random.default_rng(spec["stream_seed"])
                .integers(*spec["train"], len(starts))
                .tolist()
            )
            assert starts[0][0] == 0 and len(starts) == r["train_starts"]
            ends = ledger["training_ends"]
            assert len(ends) == len(starts) - 1
            for j, (sid, total, length, outcome) in enumerate(ends):
                assert (sid, total, length) == (
                    starts[j][1],
                    starts[j + 1][0],
                    starts[j + 1][0] - starts[j][0],
                )
                assert (
                    outcome in {"goal", "miss", "interception", "truncated", "save"}
                    and 0 < length <= 160
                )
            assert ledger["training_steps"] == r["train_steps"] == 4096
            assert 0 <= 4096 - starts[-1][0] < 160
            panel = ledger["evaluation"]
            ids = list(range(*assignment["eval"]))
            assert [row["scenario_id"] for row in panel] == ids and len(panel) == r[
                "eval_episodes"
            ] == 32
            assert all(
                row["opponent_id"] == ("direct", "dribbling")[row["scenario_id"] % 2]
                for row in panel
            )
            assert set(row["outcome"] for row in panel) <= {
                "goal",
                "miss",
                "interception",
                "truncated",
                "save",
            }
            assert dict(Counter(row["outcome"] for row in panel)) == r["eval_outcomes"]
            eval_steps = sum(row["steps"] for row in panel)
            assert eval_steps == r["eval_steps"] and all(
                0 < row["steps"] <= 160 for row in panel
            )
            assert lines(path / "evaluation_resets.jsonl") == [
                [int(t), sid]
                for t, sid in zip(
                    np.cumsum([0] + [row["steps"] for row in panel[:-1]]), ids
                )
            ]
            with ZipFile(path / "checkpoint.zip") as z:
                members = (
                    {"actor_value": "policy.optimizer"}
                    if name == "ppo"
                    else {
                        "actor": "actor.optimizer",
                        "twin_critic": "critic.optimizer",
                        "temperature": "ent_coef_optimizer",
                    }
                )
                for key, member in members.items():
                    data = torch.load(
                        BytesIO(z.read(member + ".pth")),
                        map_location="cpu",
                        weights_only=True,
                    )
                    assert {int(v["step"]) for v in data["state"].values()} == {
                        r["optimizer_steps"][key]
                    }
                    assert r["rows_per_optimizer"][key] == r["optimizer_steps"][key] * (
                        256 if name == "ppo" else 64
                    )
                state = sha256()

                def update(tensor):
                    a = tensor.detach().cpu().numpy()
                    assert np.isfinite(a).all()
                    state.update(a.tobytes())

                for v in torch.load(
                    BytesIO(z.read("policy.pth")), map_location="cpu", weights_only=True
                ).values():
                    update(v)
                if name == "sac":
                    update(
                        torch.load(
                            BytesIO(z.read("pytorch_variables.pth")),
                            map_location="cpu",
                            weights_only=True,
                        )["log_ent_coef"]
                    )
                assert state.hexdigest() == r["final_state"]
            label = f"{slot}/{name}"
            cells[label] = r
            probes[label] = {
                key: np.asarray(rec[key], dtype="float32")
                for key in ("initial_probe", "endpoint_probe")
            }
            assert all(
                a.shape == (64, 2) and np.isfinite(a).all() and np.max(np.abs(a)) <= 1
                for a in probes[label].values()
            )
    comparison = {}
    for name in ("ppo", "sac"):
        left, right = (probes[f"{slot}/{name}"] for slot in spec["devices"])
        comparison[name] = {}
        for key, a in left.items():
            delta = a.astype("float64") - right[key]
            comparison[name][key] = dict(
                equal_bytes=a.tobytes() == right[key].tobytes(),
                max_abs=float(np.max(abs(delta))),
                rms=float(np.sqrt(np.mean(delta**2))),
            )
    loads = {
        slot: dict(
            peak_worker_rss=max(s["rss"] for s in samples if s["slot"] == slot),
            min_free_ram=min(s["available"] for s in samples if s["slot"] == slot),
            min_free_disk=min(s["free"] for s in samples if s["slot"] == slot),
        )
        for slot in spec["devices"]
    }
    return dict(
        entry=entry,
        cells=cells,
        synthetic=comparison,
        resources=loads,
        train=sum(r["train_steps"] for r in cells.values()),
        eval_episodes=sum(r["eval_episodes"] for r in cells.values()),
        eval_steps=sum(r["eval_steps"] for r in cells.values()),
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1]).resolve()), indent=2, allow_nan=False))
