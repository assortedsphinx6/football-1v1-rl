"""Read-only verification of the published ledger and summary. No simulator imports."""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUTCOMES = ("pre_release_interception", "on_target_save", "off_target_contact",
            "natural_miss", "goal", "truncated")


def verify():
    receipt = json.loads((HERE / "receipt.json").read_text())
    for name, digest in receipt["sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    data = gzip.decompress((HERE / "encounters.jsonl.gz").read_bytes())
    assert hashlib.sha256(data).hexdigest() == receipt["uncompressed_ledger_sha256"]
    rows = [json.loads(line) for line in data.splitlines()]
    reg = json.loads((ROOT / "configs/shot_accuracy_v1.json").read_text())
    summary = json.loads((HERE / "summary.json").read_text())
    cells = defaultdict(list)
    seen, deviations = set(), {}
    for r in rows:
        opp, sid, deg, keeper = (r[k] for k in ("opponent_id", "scenario_id", "sigma_degrees", "keeper"))
        key = (opp, sid, deg, keeper)
        assert key not in seen
        seen.add(key)
        release, cf = r["release"], r["shot_fixed"]
        assert r["shot"] == (release is not None) == (cf is not None)
        assert 0 < r["steps"] <= 160 and 0 <= r["event_fraction"] <= 1
        assert r["outcome"] in ("interception", "save", "miss", "goal", "truncated")
        assert r["base_reward"] == {"goal": -1, "truncated": 0}.get(r["outcome"], 1)
        detail = r["outcome"]
        if release is None:
            assert detail == "interception" and r["on_target"] is None
            detail = "pre_release_interception"
        else:
            assert r["on_target"] == (abs(release["realized_y"]) < 3.66)
            if deg:
                assert -3 <= release["z"] <= 3 and deviations.setdefault(sid, release["z"]) == release["z"]
            else:
                assert release["z"] is None and release["realized_y"] == release["intended_y"]
            if detail == "save":
                assert keeper != "no_contact" and cf["time"] >= r["time"] - 1e-12
                detail = "on_target_save" if cf["outcome"] == "goal" else "off_target_contact"
            else:
                assert cf == dict(outcome=detail, time=r["time"], point=[r["ball_x"],r["ball_y"]])
                if detail == "miss":
                    detail = "natural_miss"
        assert detail == r["detail"]
        cells[opp, deg, keeper].append(r)

    expected = {(opp, i, d, k) for opp, (start, stop) in reg["pilot_intervals"].items()
                for i in range(start, stop) for d in reg["central_degrees"] + (
                    reg["sensitivity_degrees"] if opp == "adaptive" and i-start < 128 else [])
                for k in reg["keepers"]}
    assert seen == expected and len(rows) == summary["encounters"] == 4608
    assert sum(r["steps"] for r in rows) == summary["steps"]
    assert summary["elapsed_seconds"] <= reg["limits"]["seconds"]
    assert len({r["scenario_id"] for r in rows}) == 640
    assert len(cells) == len(summary["cells"]) == 24
    for published in summary["cells"]:
        group = cells[published["opponent"], published["sigma_degrees"], published["keeper"]]
        counts = Counter(r["detail"] for r in group)
        assert all(counts[k] == published[k] for k in OUTCOMES)
        i, s, c, m, g, t = (counts[k] for k in OUTCOMES)
        n = len(group)
        assert n == published["assigned"] and t == 0
        assert published["active_defense_per_assigned"] == (i+s)/n
        assert published["prevention_all_assigned"] == (i+s+c+m)/n
        assert published["shot_fixed_goals_saved"] == s
        assert published["on_target_releases"] == s+g and published["releases"] == n-i
    y = {(r["scenario_id"],r["sigma_degrees"],r["keeper"]): int(r["base_reward"] == 1) for r in rows}
    contrasts = dict(summary["descriptive_contrasts"], **{"adaptive/4-0/all": summary["primary"]})
    for name, reported in contrasts.items():
        opp, pair, sample = name.split("/")
        d = int(pair.split("-")[0])
        ids = range(*reg["pilot_intervals"][opp])
        if sample == "subset":
            ids = ids[:128]
        effects = np.array([y[j,d,"rush"]-y[j,d,"angle"]-y[j,0,"rush"]+y[j,0,"angle"] for j in ids])
        assert reported["estimate_pp"] == 100 * effects.mean()
        rng = np.random.default_rng(reg["bootstrap"]["seed"])
        draws = []
        for first in range(0, 20000, 200):
            draws.extend(100*rng.choice(effects, size=(200,len(ids))).mean(axis=1))
        assert np.array_equal(np.percentile(draws,[2.5,97.5]), reported["interval_pp"])
    print(f"Verified {len(rows)} encounters, {len(cells)} cells, {len(contrasts)} paired contrasts and file hashes.")


if __name__ == "__main__":
    verify()
