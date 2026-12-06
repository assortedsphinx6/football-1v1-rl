"""Offline custody checks of stored snapshot tensors, Adam counters and replay digests."""
import hashlib
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from reconcile import ARMS, GATE, INSERT, OUT, ROOT, SEEDS, STEPS, np, read, save_rows

sys.path.insert(0, str(OUT.parents[2]/"src"))
import torch


def digest(data):
    return hashlib.sha256(data).hexdigest()


def audit(seeds=SEEDS):
    rows = []
    for seed in seeds:
        for arm in ARMS:
            folder=ROOT/f"{seed}-{arm}"
            ins=np.fromfile(folder/"insertions.bin",dtype=INSERT)
            for step in STEPS:
                path=folder/f"snapshot-{step}.pt"
                data=torch.load(path,map_location="cpu",weights_only=False)
                meta=read(path.with_suffix(".json"))
                assert digest(path.read_bytes())==meta["sha256"]
                h=hashlib.sha256()
                for tensor in (*data["policy"].values(),data["temperature"]):
                    h.update(tensor.detach().numpy().tobytes())
                assert h.hexdigest()==meta["learner_sha256"]
                expected=max(0,step-512)
                assert data["num_timesteps"]==data["replay"]["pos"]==step
                assert data["updates"]==expected and not data["replay"]["full"]
                for opt in data["optimizers"]:
                    assert {int(v["step"]) for v in opt["state"].values()}==({expected} if expected else set())
                assert len(data["optimizers"])==3 and data["replay"]["capacity"]==100000
                witness = ins[:step]
                assert data["replay"]["insertions_sha256"]==(digest(witness.tobytes()) if step else None)
                for key,field in dict(observations="obs",actions="action",next_observations="next_obs",
                                      rewards="reward",dones="done",timeouts="timeout").items():
                    assert data["replay"]["live"][key]==digest(witness[field].astype("<f4").tobytes())
                assert set(data["rng"])=={"python","numpy","torch","stream","action","env"}
                assert data["config_sha256"]==digest((OUT.parents[2]/"configs/m3_official.json").read_bytes())
                assert data["registration_sha256"]==digest((GATE/"registration.json").read_bytes())
                rows.append(dict(seed=seed,arm=arm,step=step,updates_per_optimizer=expected,
                                 scenario_draws=data["episode"]["draws"],snapshot_sha256=meta["sha256"],
                                 learner_sha256=meta["learner_sha256"],alpha=float(data["temperature"].exp())))
    save_rows("snapshots.csv",rows)


if __name__=="__main__":
    assert read(OUT/"invocation.json")["exit_code"]==0
    audit()
