"""Read-only realized external terminal returns and replay custody."""

import csv
import gzip
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path
import subprocess
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PIN = "8b92ab7b4efd2e0abec0f353cd9fbce07a224f86"


def blob(name):
    return subprocess.check_output(
        ["git", "show", f"{PIN}:results/r2/empirical/{name}"], cwd=ROOT
    )


def build():
    groups = defaultdict(list)
    sources = {}
    for stage in ("m3_final", "m4_final"):
        p = ROOT / "results" / stage / "episodes.csv.gz"
        sources[stage] = hashlib.sha256(p.read_bytes()).hexdigest()
        with gzip.open(p, "rt") as f:
            for row in csv.DictReader(f):
                g = float(row["base_reward"])
                t = int(row["steps"])
                assert t >= 1 and row["truncated"] == "False"
                assert row["outcome"] in ("save", "interception", "miss", "goal")
                assert g == (-1 if row["outcome"] == "goal" else 1)
                for outcome in ("all", row["outcome"]):
                    groups[stage, row["policy"], row["opponent_id"], outcome].append(
                        (g, t)
                    )
    raw = blob("native_cells.zip")
    sources["r2a"] = hashlib.sha256(raw).hexdigest()
    expected = json.loads(blob("reconciled.json"))["raw_files"]
    registered = {
        name: digest
        for digest, name in (
            line.split() for line in blob("evidence.sha256").decode().splitlines()
        )
    }
    assert sources["r2a"] == registered["native_cells.zip"]
    rare = []
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for name in z.namelist():
            data = z.read(name)
            assert hashlib.sha256(data).hexdigest() == expected[name]
            short = Path(name).name
            if short in ("102400-fresh.jsonl", "102400-adaptive.jsonl"):
                folder = name.rsplit("/", 1)[0]
                bank = "adaptive" if "adaptive" in short else "fresh"
                for sid, n, outcome, *_ in map(json.loads, data.splitlines()):
                    assert (
                        outcome in ("goal", "interception", "save", "miss")
                        and 1 <= n <= 160
                    )
                    opp = (
                        "adaptive"
                        if bank == "adaptive"
                        else ("direct", "dribbling")[sid % 2]
                    )
                    for label in ("all", outcome):
                        groups["r2a_terminal", folder, opp, label].append(
                            (-1 if outcome == "goal" else 1, n)
                        )
            if not name.endswith("/training.jsonl"):
                continue
            folder = name.rsplit("/", 1)[0]
            checkpoint = json.loads(z.read(folder + "/checkpoint-102400.json"))
            records = {
                r["transition"]: r
                for r in checkpoint["monitor"]["interception_exposures"]
            }
            previous = 0
            for end, sid, n, outcome in map(json.loads, data.splitlines()):
                assert (
                    1 <= n <= 160
                    and end - previous == n
                    and outcome in ("goal", "interception", "save", "miss")
                )
                previous = end
                for label in ("all", outcome):
                    groups[
                        "r2a_train", folder, ("direct", "dribbling")[sid % 2], label
                    ].append((1 if outcome != "goal" else -1, n))
                if outcome == "interception":
                    r = records.pop(end)
                    assert sid == r["scenario_id"]
                    # Last possible use is the update immediately before this ring slot is overwritten.
                    lo = max(513, end)
                    hi = min(102400, end + 100000 - 1)
                    assert (
                        not r["samples"]
                        or lo <= r["first_sample_step"] <= r["last_sample_step"] <= hi
                    )
                    # At each native update the buffer is sampled after its new transition has been added.
                    # Residence of a precursor inserted at j is [j,min(102400,j+99999)] in the buffer.
                    precursor_steps = range(end - n + 1, end)
                    precursor_eligible = sum(
                        max(0, min(102400, j + 99999) - max(513, j) + 1)
                        for j in precursor_steps
                    )
                    assert (
                        bool(r["samples"])
                        == (r["first_sample_step"] is not None)
                        == (r["last_sample_step"] is not None)
                    )
                    rare.append(
                        dict(
                            precursor_eligible_row_updates=precursor_eligible,
                            cell=folder,
                            scenario_id=sid,
                            terminal_step=end,
                            precursor_first=end - n + 1,
                            precursor_rows=n - 1,
                            first_eligible_update=lo,
                            last_eligible_update=hi,
                            sampled=r["samples"],
                            first_sample=r["first_sample_step"],
                            last_sample=r["last_sample_step"],
                        )
                    )
            assert not records
    returns = []
    for (stage, policy, opp, outcome), x in groups.items():
        reward, steps = np.array(x).T
        returns.append(
            dict(
                stage=stage,
                policy=policy,
                opponent=opp,
                outcome=outcome,
                n=len(x),
                **{
                    str(g): float(np.mean(reward * g ** (steps - 1)))
                    for g in (0.98, 0.99, 0.995, 1.0)
                },
            )
        )
    for name, rows in (
        ("discounted_external.csv", returns),
        ("precursor_residence.csv", rare),
    ):
        with (HERE / name).open("w", newline="") as f:
            w = csv.DictWriter(f, rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    print(
        json.dumps(
            dict(
                hashes=sources,
                interceptions=len(rare),
                precursor_rows=sum(x["precursor_rows"] for x in rare),
                terminal_draws=sum(x["sampled"] for x in rare),
                groups=len(returns),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    build()
