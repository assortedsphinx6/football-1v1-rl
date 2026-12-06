"""Read-only adjudication of five saved fresh ledgers; no simulator imports."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import subprocess

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EVIDENCE = "results/m3_failure_modes/"
ACCEPTED = "2e3c5d0349ab81906feaa1fda568a040ac6e428e"


def published(name):
    return subprocess.check_output(["git", "show", ACCEPTED + ":" + EVIDENCE + name], cwd=ROOT)


def report():
    snapshots = list(csv.DictReader(published("d1_recovery_results/snapshots.csv").decode().splitlines()))
    cells, ledgers = {}, {}
    for seed in (101, 102, 103):
        recovered = seed == 103
        directory = ROOT / "artifacts" / ("d1-seed103-recovery-v1" if recovered else "d1-temperature-v1")
        manifest = "d1_recovery_results/recovery_inventory.csv" if recovered else "d1_scientific/artifact_manifest.csv"
        hashes = {r["path"]: r for r in csv.DictReader(published(manifest).decode().splitlines())}
        for arm in ("auto", "auto_0.01"):
            key = f"{seed}-{arm}"
            stem = key + "/snapshot-40960"
            name = stem + ".fresh.json"
            if key == "102-auto_0.01":
                assert name not in hashes and not (directory / name).exists()
                continue
            for path in (name, stem + ".json", stem + ".pt"):
                payload = (directory / path).read_bytes()
                assert len(payload) == int(hashes[path]["bytes"])
                assert hashlib.sha256(payload).hexdigest() == hashes[path]["sha256"]
            meta = json.loads((directory / (stem + ".json")).read_bytes())
            saved = next(s for s in snapshots if (s["seed"], s["arm"], s["step"]) == (str(seed), arm, "40960"))
            assert meta["sha256"] == hashes[stem + ".pt"]["sha256"] == saved["snapshot_sha256"]
            assert meta["learner_sha256"] == saved["learner_sha256"]
            rows = json.loads((directory / name).read_bytes())
            assert [i for i, _, _ in rows] == list(range(950021000, 950021100))
            assert all(1 <= n <= 160 and o in ("goal", "save", "miss", "interception") for i,n,o in rows)
            counts = Counter(o for _,_,o in rows)
            ledgers[key] = np.array([int(o != "goal") for _,_,o in rows])
            cells[key] = dict(steps=sum(n for _,n,_ in rows), prevention_pp=int(ledgers[key].sum()),
                              outcomes={k: counts[k] for k in ("goal","save","miss","interception")},
                              ledger_sha256=hashes[name]["sha256"], snapshot_sha256=meta["sha256"],
                              learner_sha256=meta["learner_sha256"])
    rng = np.random.default_rng(131)
    idx = np.concatenate([rng.choice(np.arange(k,100,2),(20000,50)) for k in (0,1)],axis=1)
    pairs, diffs = {}, []
    for seed in (101,103):
        delta = ledgers[f"{seed}-auto_0.01"] - ledgers[f"{seed}-auto"]
        diffs.append(delta)
        pairs[seed] = dict(gains=int((delta>0).sum()), losses=int((delta<0).sum()),
                           delta_pp=float(delta.sum()), ci95_pp=np.quantile(delta[idx].mean(axis=1)*100,[.025,.975]).tolist())
    known = sum(p["delta_pp"] for p in pairs.values())
    control = cells["102-auto"]["prevention_pp"]
    return dict(accepted=ACCEPTED,cells=cells,pairs=pairs,
                complete_pair_mean_pp=known/2,
                complete_pair_mean_ci95_pp=np.quantile(np.mean(diffs,axis=0)[idx].mean(axis=1)*100,[.025,.975]).tolist(),
                three_pair_identification_interval_pp=[(known-control)/3,(known+100-control)/3],
                missing="102-auto_0.01 fresh ledger and terminal live-state isolation unresolved",
                new_interactions=0)


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
