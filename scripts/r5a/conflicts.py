"""Descriptive cross-behavior label differences on shared observed states in saved data."""

from collections import defaultdict
import itertools
import json
from pathlib import Path

import numpy as np


from study import RAW, SIZES, load_data, write_json


def main():
    summary = []
    for size in SIZES:
        d = load_data(size)
        for split in (0, 1):
            for phase in (0, 1):
                idx = np.flatnonzero((d["split"] == split) & (d["obs"][:, 12] == phase))
                matches = defaultdict(list)
                for i in idx:
                    key = (int(d["scenario_id"][i]), d["obs"][i].tobytes())
                    matches[key].append(i)
                distances = []
                conflicts = shared = rows = postreset = 0
                for group in matches.values():
                    if len(group) < 2:
                        continue
                    pairs = [
                        (i, j)
                        for i, j in itertools.combinations(group, 2)
                        if d["behavior"][i] != d["behavior"][j]
                    ]
                    if not pairs:
                        continue
                    ds = [
                        float(np.linalg.norm(d["action"][i] - d["action"][j]))
                        for i, j in pairs
                    ]
                    distances += ds
                    shared += 1
                    postreset += int(d["step"][group[0]] > 0)
                    conflicts += int(max(ds) > 0)
                    rows += len(group)
                summary.append(
                    dict(
                        size=size,
                        split=split,
                        phase=phase,
                        total_rows=len(idx),
                        shared_state_rows=rows,
                        shared_states=shared,
                        shared_after_reset=postreset,
                        conflicting_states=conflicts,
                        action_pairs=len(distances),
                        pairs_with_different_actions=sum(x > 0 for x in distances),
                        mean_l2=float(np.mean(distances)) if distances else None,
                    )
                )
    out = Path("results/r5a/shared_states.json")
    if out.exists():
        assert json.loads(out.read_bytes()) == summary
    else:
        write_json(out, summary)


if __name__ == "__main__":
    main()
