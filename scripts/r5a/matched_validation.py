"""Post hoc same-row endpoint diagnostics for all 12 saved policies; no fitting."""

import json
import torch
from study import cells, load_data, RAW, RESULT, restore, name, write_json


def main():
    d = load_data(300)
    out = []
    for size, seed, method in cells():
        m = restore(RAW / name(size, seed, method) / "checkpoint.pt", seed, method)
        for phase in (0, 1):
            mask = (d["split"] == 1) & (d["obs"][:, 12] == phase)
            b = {
                k: torch.tensor(d[k][mask])
                for k in ("obs", "action", "next_obs", "reward", "terminated")
            }
            diag = m.diagnostics(b)
            out.append(dict(size=size, seed=seed, method=method, phase=phase, **diag))
    p = RESULT / "matched_validation.json"
    if p.exists():
        assert json.loads(p.read_bytes()) == out
    else:
        write_json(p, out)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
