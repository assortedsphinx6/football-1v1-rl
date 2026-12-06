"""Immutable inputs, paired designs and fitting mechanics for the R5 second wave."""

from pathlib import Path
import hashlib
import json
import numpy as np
import torch

from football_rl import offline_collect_r5 as pool
from football_rl import offline_learning as ol
from football_rl.offline_data import (
    ROOT,
    config,
    require,
    file_hash,
    array_hash,
    write_json,
)

RES = ROOT / "results/r5b"
OUT = ROOT / "artifacts/r5b-v1"
DIGEST = "a0a5601357e3d5ee5db6bc4c95d374c97c1749511ff6051972ba6371551fc30a"
ARMS = ("mixed", "competent", "native", "phase", "episode", "cross")


def inputs():
    return pool.read(pool.RAW / "1500", DIGEST, pool.allow_list())


def rows_for(d, arm, split):
    mask = d["split"] == split
    if arm in ("mixed", "competent"):
        mask &= d["scenario_id"] < pool.BASE + 300
    if arm == "competent":
        mask &= d["behavior"] < 2
    return np.flatnonzero(mask)


def probabilities(d, rows, arm):
    if arm in ("mixed", "competent", "episode"):
        count = np.bincount(d["episode"][rows])
        p = 1.0 / count[d["episode"][rows]]
    elif arm == "phase":
        phase = d["obs"][rows, 12].astype(int)
        p = 1.0 / np.bincount(phase)[phase]
    else:
        p = np.ones(len(rows))
    return p / p.sum()


def coverage_gate(d):
    census = {}
    for arm in ARMS:
        rows = rows_for(d, arm, 0)
        test = rows_for(d, arm, 1)
        group = arm in ("mixed", "competent")
        count = 2 if arm == "competent" else 4
        require(
            len(set(d["scenario_id"][rows])) == (240 if group else 480)
            and len(set(d["scenario_id"][test])) == (60 if group else 120)
            and not set(d["scenario_id"][test]).intersection(d["scenario_id"][rows]),
            "support/split",
        )
        for s, idx in enumerate([rows, test]):
            require(
                set(np.unique(d["behavior"][idx])) == set(range(count)),
                "behavior cells",
            )
            for o in (0, 1):
                subset = idx[d["opponent"][idx] == o]
                r = d["reward"][subset]
                require(
                    min(np.sum(r == 1), np.sum(r == -1)) >= (10 if s == 0 else 2),
                    "outcome coverage",
                )
                for b in range(count):
                    strata = subset[d["behavior"][subset] == b]
                    require(
                        len(set(d["episode"][strata])) >= (60 if s == 0 else 15),
                        "episode support",
                    )
                    require(
                        min(np.sum(d["obs"][strata, 12] == phase) for phase in (0, 1))
                        >= 10,
                        "phase support",
                    )
            require(
                np.sum(d["outcome"][idx] == 3) >= (10 if s == 0 else 2),
                "interception coverage",
            )
        p = probabilities(d, rows, arm)
        require(
            np.isfinite(p).all() and np.all(p > 0) and np.isclose(p.sum(), 1),
            "probabilities",
        )
        mass = lambda k: {
            str(i): float(p[d[k][rows] == i].sum()) for i in np.unique(d[k][rows])
        }
        census[arm] = dict(
            rows=len(rows),
            val_rows=len(test),
            eligible=array_hash({"row": rows}),
            probabilities=array_hash({"p": p}),
            behavior_mass=mass("behavior"),
            episode_mass=mass("episode"),
            flight_mass=float(p[d["obs"][rows, 12] == 1].sum()),
        )
    return census


def design(base):
    rows = []
    for arm in ARMS:
        for i in range(3):
            for j in (range(3) if arm == "cross" else [i]):
                cross = arm == "cross"
                for method in ("bc", "iql"):
                    rows.append(
                        dict(
                            id=f"{arm}-{i}-{j}-{method}",
                            arm=arm,
                            i=i,
                            j=j,
                            method=method,
                            actor=base + (300 if cross else 0) + i,
                            critic=base + 100 + (0 if cross else i),
                            row=base + (400 if cross else 200) + j,
                            extra=base + 500 + j,
                        )
                    )
    require(len(rows) == 48, "registered cell count")
    return rows


def model_for(spec):
    c = dict(config()["learning"], critic_seed_base=spec["critic"] - spec["actor"])
    return ol.Learner(spec["method"], spec["actor"], c)


def actor_only_update(m, critic_batch, actor_batch):
    """Native V → actor → twin Q → target, with actor-only index replacement."""
    b = critic_batch
    s, a = b["obs"], b["action"]
    x, u = actor_batch["obs"], actor_batch["action"]
    with torch.no_grad():
        q = torch.minimum(*m.q_pair(m.targets, s, a))
    ol.step(
        ol.expectile(q, m.value(s).flatten(), m.c["expectile"]).mean(),
        m.optimizers["value"],
    )
    with torch.no_grad():
        qa = torch.minimum(*m.q_pair(m.targets, x, u))
        weight = ol.weights(qa, m.value(x).flatten(), m.c)
    ol.step(-(weight * m.actor.log_prob(x, u)).mean(), m.optimizers["actor"])
    with torch.no_grad():
        y = ol.bellman(
            b["reward"], b["terminated"], m.value(b["next_obs"]).flatten(), m.c["gamma"]
        )
    q1, q2 = m.q_pair(m.critics, s, a)
    ol.step(
        (q1 - y).square().mean() + (q2 - y).square().mean(),
        m.optimizers["joint_critics"],
    )
    ol.polyak(m.targets, m.critics, m.c["polyak"])


class Sampler:
    def __init__(self, d, arm):
        self.rows = rows_for(d, arm, 0)
        self.probs = probabilities(d, self.rows, arm)
        self.phase = [self.rows[d["obs"][self.rows, 12] == p] for p in (0, 1)]
        self.arm = arm

    def draw(self, rng):
        if self.arm == "phase":
            return np.concatenate([rng.choice(rows, 64) for rows in self.phase])
        if self.arm in ("native", "cross"):
            return rng.choice(self.rows, 128)
        return rng.choice(self.rows, 128, p=self.probs)
