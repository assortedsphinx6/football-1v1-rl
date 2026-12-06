"""Post-registered descriptive endpoint checks on the frozen validation rows."""

import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path.cwd()
from study import RAW, SEEDS, SIZES, load_data, restore, name, write_json


def main():
    result = []
    for size in SIZES:
        d = load_data(size)
        retained = np.flatnonzero(d["split"] == 1)
        terminal = np.flatnonzero(d["outcome"] != 0)
        end = terminal[np.searchsorted(terminal, retained)]
        target = d["reward"][end] * 0.99 ** (end - retained)
        # Undiscounted complete-episode reward is treated as observed only at true terminal.
        complete = d["terminated"][end]
        obs = torch.from_numpy(d["obs"][retained])
        action = torch.from_numpy(d["action"][retained])
        for seed in SEEDS:
            ckpt = RAW / name(size, seed, "iql") / "checkpoint.pt"
            m = restore(ckpt, seed, "iql")
            with torch.inference_mode():
                q = torch.minimum(*m.q_pair(m.targets, obs, action)).numpy()
            for phase in (0, 1):
                mask = (d["obs"][retained, 12] == phase) & complete
                err = q[mask] - target[mask]
                result.append(
                    dict(
                        size=size,
                        seed=seed,
                        phase=phase,
                        rows=int(mask.sum()),
                        excluded_trunc=int((~complete).sum()),
                        q_minus_behavior_return_bias=float(err.mean()),
                        rmse=float(np.sqrt((err**2).mean())),
                        outside_bound=int((abs(q[mask]) > 1).sum()),
                    )
                )
    out = ROOT / "results/r5a/validation_mc.json"
    if out.exists():
        assert json.loads(out.read_bytes()) == result
    else:
        write_json(out, result)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
