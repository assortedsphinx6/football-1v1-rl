"""Saved-data action conflicts, critic calibration, gradients and IQL action ranking."""

import itertools
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from core import *
from football_rl.env import project_motion
from football_rl.offline_data import BEHAVIORS, OUTCOMES


def project(a):
    return a / np.maximum(1, np.linalg.norm(a, axis=-1, keepdims=True))


def conflicts(d):
    cfg = pool.pitch()
    scales = np.array([25, 12, 6, 6, 25, 12, 4.5, 4.5, 25, 12, 25, 25, 1, 8])
    x = d["obs"] * scales
    raw = d["action"].astype(float)
    projected = project(raw)
    _, effective = project_motion(x[:, 4:6], x[:, 6:8], projected, cfg, cfg.dt)
    order = {
        (int(s), int(b), int(t)): i
        for i, (s, b, t) in enumerate(zip(d["scenario_id"], d["behavior"], d["step"]))
        if s < pool.BASE + 300
    }
    out = []
    for split in (0, 1):
        for a, b in itertools.combinations(range(4), 2):
            pairs = [
                (i, order[s, b, t])
                for (s, k, t), i in order.items()
                if k == a and (s, b, t) in order and d["split"][i] == split
            ]
            i, j = np.array(pairs).T
            delta = x[i] - x[j]
            exact = (delta == 0).all(1)
            # Physical Euclidean tolerances per object: 0.5 m position, 0.5 m/s velocity.
            near = (~exact) & (delta[:, 12] == 0)
            for off in (0, 2, 4, 6, 8, 10):
                near &= np.linalg.norm(delta[:, off : off + 2], axis=1) <= 0.5
            for kind, mask in [("exact", exact), ("near", near)]:
                for phase in (0, 1):
                    keep = mask & (x[i, 12] == phase)
                    row = dict(
                        split=split,
                        pair=[BEHAVIORS[a], BEHAVIORS[b]],
                        match=kind,
                        phase=phase,
                        n=int(keep.sum()),
                    )
                    if keep.any():
                        ii, jj = i[keep], j[keep]
                        row["starts"] = len(set(d["scenario_id"][ii]))
                        for k, vals in [
                            ("submitted", raw),
                            ("desired_mps", 4.5 * projected),
                            ("next_keeper_mps", effective),
                        ]:
                            v = np.linalg.norm(vals[ii] - vals[jj], axis=1)
                            row[k] = dict(
                                mean=float(v.mean()),
                                median=float(np.median(v)),
                                duplicate=int(np.sum(v <= 1e-6)),
                            )
                    out.append(row)
    return out


def analyze_model(d, m):
    select = np.flatnonzero(d["split"] == 1)
    terminal = np.flatnonzero(d["outcome"] != 0)
    result = []
    for phase in (0, 1):
        ix = select[d["obs"][select, 12] == phase]
        s = torch.tensor(d["obs"][ix])
        a = torch.tensor(d["action"][ix])
        with torch.no_grad():
            q = torch.minimum(*m.q_pair(m.targets, s, a))
            v = m.value(s).flatten()
            w = ol.weights(q, v, m.c)
            y = ol.bellman(
                torch.tensor(d["reward"][ix]),
                torch.tensor(d["terminated"][ix]),
                m.value(torch.tensor(d["next_obs"][ix])).flatten(),
                0.99,
            )
        end = terminal[np.searchsorted(terminal, ix)]
        realized = d["reward"][end] * (0.99 ** (end - ix))

        def grad(factor):
            g = torch.autograd.grad(
                -(factor * m.actor.log_prob(s, a)).mean(), m.actor.parameters()
            )
            return torch.cat([v.flatten() for v in g]).double()

        u, g = grad(1), grad(w)
        cos = torch.nn.functional.cosine_similarity(u, g, dim=0).clamp(-1, 1)
        result.append(
            dict(
                phase=phase,
                n=len(s),
                ess_fraction=float(w.sum().square() / (len(w) * w.square().sum())),
                gradient_angle_deg=float(torch.rad2deg(cos.acos())),
                gradient_norms=[float(u.norm()), float(g.norm())],
                weight_quantiles=np.quantile(
                    w.numpy(), [0, 0.25, 0.5, 0.75, 1]
                ).tolist(),
                q_td_rmse=float((q - y).square().mean().sqrt()),
                q_mc_rmse=float(np.sqrt(np.mean((q.numpy() - realized) ** 2))),
                q_mc_bias=float(np.mean(q.numpy() - realized)),
                q_outside=int((q.abs() > 1).sum()),
            )
        )
    resets = np.array(
        [
            np.flatnonzero(
                (d["step"] == 0)
                & (d["scenario_id"] < pool.BASE + 300)
                & (d["split"] == 1)
                & (d["behavior"] == b)
            )
            for b in range(4)
        ]
    ).T
    records = []
    for ix in resets:
        require(len(set(d["scenario_id"][ix])) == 1, "paired reset")
        s = torch.tensor(d["obs"][ix])
        a = torch.tensor(d["action"][ix])
        with torch.no_grad():
            q = torch.minimum(*m.q_pair(m.targets, s, a))
            v = m.value(s).flatten()
            w = ol.weights(q, v, m.c)
            pred = m.actor(s)[0]
        end = terminal[np.searchsorted(terminal, ix)]
        records.append(
            dict(
                sid=int(d["scenario_id"][ix[0]]),
                q=q.tolist(),
                weight=w.tolist(),
                prediction=pred.tolist(),
                action_distance=(a - pred).norm(dim=1).tolist(),
                distance_to_label_mean=float((pred - a.mean(0)).norm()),
                demonstrated_discounted_return=(
                    d["reward"][end] * (0.99 ** (end - ix))
                ).tolist(),
            )
        )
    return dict(calibration=result, reset_rankings=records)


def archive_models():
    for r in json.loads((ROOT / "results/r5a/fits.json").read_bytes())["fits"]:
        if r["method"] == "iql":
            name = f'{r["size"]}-{r["seed"]}-iql'
            yield "r5a-" + name, pool.RAW / name / "checkpoint.pt", r["checkpoint"]
    historical = ROOT / "results/m4_fits"
    for k in range(3):
        name = f"iql-s{k}"
        p = (
            ROOT.parent
            / "football-1v1-rl/artifacts/m4-mixed-paired-v1/official-fits-01"
            / name
            / "checkpoint.pt"
        )
        yield "m4-" + name, p, json.loads(
            (historical / name / "run.json").read_bytes()
        )["checkpoint_sha256"]


def load_model(path, digest):
    require(file_hash(path) == digest, "model custody")
    m = ol.Learner("iql", 0, config()["learning"])
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state"])
    return m.eval()


def main():
    d = inputs()
    end = np.flatnonzero(d["outcome"] != 0)
    episode_out = d["outcome"][end][d["episode"]]
    counts = Counter(zip(d["split"], d["obs"][:, 12], d["behavior"], episode_out))
    out = dict(
        conflicts=conflicts(d),
        phase_behavior_outcome=[
            dict(
                split=int(s),
                phase=int(p),
                behavior=BEHAVIORS[b],
                outcome=OUTCOMES[o],
                rows=n,
            )
            for (s, p, b, o), n in counts.items()
        ],
        models={},
    )
    for name, path, sha in archive_models():
        out["models"][name] = dict(
            sha256=sha, **analyze_model(d, load_model(path, sha))
        )
    target = Path(sys.argv[1])
    write_json(target, out)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
