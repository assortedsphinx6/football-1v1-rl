"""Frozen M4 transition schema, grouped assignment and pre-fit checks (no rollouts)."""

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from .opponents import BANKS, TRAIN_OPPONENTS

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/m4_offline.json"
BEHAVIORS = ("greedy", "rush", "angle", "random")
SPLITS = ("train", "validation", "smoke")
OUTCOMES = ("ongoing", "goal", "save", "interception", "miss", "truncated")
CODES = dict(
    behavior=BEHAVIORS, opponent=TRAIN_OPPONENTS, split=SPLITS, outcome=OUTCOMES
)
SCHEMA = {
    "obs": ("float32", (14,)),
    "action": ("float32", (2,)),
    "next_obs": ("float32", (14,)),
    "reward": ("float32", ()),
    "terminated": ("bool", ()),
    "truncated": ("bool", ()),
    "episode": ("int32", ()),
    "step": ("int32", ()),
    "scenario_id": ("int64", ()),
    **{key: ("uint8", ()) for key in CODES},
}


def require(test, message):
    if not test:
        raise ValueError(message)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    with Path(path).open("x") as f:
        json.dump(data, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()


def config():
    cfg = json.loads(CONFIG.read_text())
    env = cfg["environment"]
    require(file_hash(ROOT / env["config"]) == env["sha256"], "environment config hash")
    require(list(BEHAVIORS) == cfg["collection"]["behaviors"], "behavior dictionary")
    require([BANKS["train"].start, BANKS["train"].stop] == env["range"], "bank range")
    return cfg


def array_hash(arrays, mask=slice(None)):
    digest = hashlib.sha256()
    for key in sorted(arrays):
        a = np.ascontiguousarray(arrays[key][mask])
        digest.update(canonical([key, a.dtype.str, a.shape]))
        digest.update(a.tobytes())
    return digest.hexdigest()


def schedule(cfg, excluded, *, smoke=False):
    """Return one ordered (scenario, behavior code, opponent code, split code) per episode."""
    c = cfg["collection"]
    design = cfg["preflight"] if smoke else c
    draw = np.random.default_rng(design["scenario_seed"])
    split = np.random.default_rng(c["split_seed"])
    used = set(excluded)
    plan = []
    bank = BANKS["train"]
    for cell in c["cells"][:2] if smoke else c["cells"]:
        family, opponent = cell.split("/")
        parity = TRAIN_OPPONENTS.index(opponent)
        ids = []
        while len(ids) < (1 if smoke else c["ids_per_cell"]):
            sid = bank.start + 2 * int(draw.integers(len(bank) // 2)) + parity
            if sid not in used:
                ids.append(sid)
                used.add(sid)
        train = (
            set(split.permutation(ids)[: c["training_ids_per_cell"]])
            if not smoke
            else set()
        )
        for sid in ids:
            partition = 2 if smoke else int(sid not in train)
            for behavior in range(len(BEHAVIORS) if family == "common" else 1):
                plan.append((sid, behavior, parity, partition))
    return plan


def validate(d, *, plan=None, excluded=()):
    require(set(d) == set(SCHEMA), "transition schema keys")
    n = len(d["obs"])
    require(n > 0, "empty dataset")
    for key, (dtype, shape) in SCHEMA.items():
        a = d[key]
        require(a.dtype == dtype and a.shape == (n, *shape), f"{key} dtype/shape")
        require(np.isfinite(a).all(), f"{key} nonfinite")
    for key, labels in CODES.items():
        require((d[key] < len(labels)).all(), f"{key} code")
    require((np.abs(d["action"]) <= 1).all(), "submitted action range")
    for key in ("obs", "next_obs"):
        lower = np.array([0, -1, -1, -1] * 3 + [0, 0], dtype=np.float32)
        require(
            ((lower <= d[key]) & (d[key] <= 1)).all(), "normalized observation range"
        )
        require(np.isin(d[key][:, 12], (0, 1)).all(), "phase flag")
    sid = d["scenario_id"]
    require(
        ((sid >= BANKS["train"].start) & (sid < BANKS["train"].stop)).all(),
        "training bank",
    )
    require(not set(sid).intersection(excluded), "excluded scenario ID")
    require(np.array_equal(sid % 2, d["opponent"]), "opponent assignment")
    code = d["outcome"]
    require(
        np.array_equal(d["reward"], np.array([0, -1, 1, 1, 1, 0])[code]),
        "sparse reward",
    )
    require(np.array_equal(d["truncated"], code == 5), "truncation flag")
    require(np.array_equal(d["terminated"], (code > 0) & (code < 5)), "terminal flag")
    require((d["next_obs"][code == 5, 13] == 1).all(), "timeout final observation")
    require((d["next_obs"][code == 3, 12] == 0).all(), "interception phase")
    starts = np.r_[0, np.flatnonzero(np.diff(d["episode"])) + 1]
    stops = np.r_[starts[1:], n]
    require(
        np.array_equal(d["episode"][starts], np.arange(len(starts))), "episode order"
    )
    last = np.zeros(n, bool)
    last[stops - 1] = True
    require(np.array_equal(last, code != 0), "episode incomplete or crosses terminal")
    require(
        np.array_equal(d["next_obs"][:-1][~last[:-1]], d["obs"][1:][~last[:-1]]),
        "continuity",
    )
    assignments = {}
    seen = set()
    episodes = []
    for ep, (i, j) in enumerate(zip(starts, stops)):
        require(np.array_equal(d["step"][i:j], np.arange(j - i)), "step order")
        row = tuple(
            int(d[k][i]) for k in ("scenario_id", "behavior", "opponent", "split")
        )
        scenario, behavior, opponent, partition = row
        require(
            all(
                (d[k][i:j] == v).all()
                for k, v in zip(("scenario_id", "behavior", "opponent", "split"), row)
            ),
            "episode metadata",
        )
        first, group = assignments.setdefault(scenario, (i, partition))
        require(
            group == partition and np.array_equal(d["obs"][i], d["obs"][first]),
            "group split/start",
        )
        require((scenario, behavior) not in seen, "duplicate scenario/behavior")
        seen.add((scenario, behavior))
        if plan is not None:
            require(ep < len(plan) and row == tuple(plan[ep]), "collection allocation")
        episodes.append(
            dict(
                episode=ep,
                scenario_id=scenario,
                behavior=BEHAVIORS[behavior],
                opponent=TRAIN_OPPONENTS[opponent],
                split=SPLITS[partition],
                rows=int(j - i),
                outcome=OUTCOMES[code[j - 1]],
                reward=int(d["reward"][j - 1]),
            )
        )
    require(plan is None or len(plan) == len(episodes), "allocation incomplete")
    return episodes


def coverage(d, episodes, cfg, *, official):
    thresholds = cfg["coverage"]
    issues = []
    per_group = []
    for split in np.unique(d["split"]):
        for opponent in np.unique(d["opponent"]):
            group = (d["split"] == split) & (d["opponent"] == opponent)
            if not group.any():
                continue
            if official and split == 0:
                for label, field, value in (
                    ("positive", "min_positive_per_train_opponent", 1),
                    ("negative", "min_negative_per_train_opponent", -1),
                ):
                    if np.sum(d["reward"][group] == value) < thresholds[field]:
                        issues.append(
                            f"{TRAIN_OPPONENTS[opponent]} too few {label} episodes"
                        )
                if (
                    d["obs"][group, 12].sum()
                    < thresholds["min_flight_rows_per_train_opponent"]
                ):
                    issues.append(f"{TRAIN_OPPONENTS[opponent]} too few flight rows")
            for b in range(len(BEHAVIORS)):
                mask = group & (d["behavior"] == b)
                if not mask.any():
                    continue
                ends = d["outcome"][mask]
                acts = d["action"][mask]
                obs = d["obs"][mask]
                terminal = ends != 0
                n = int(terminal.sum())
                per_group.append(
                    dict(
                        split=SPLITS[split],
                        opponent=TRAIN_OPPONENTS[opponent],
                        behavior=BEHAVIORS[b],
                        rows=len(obs),
                        episodes=n,
                        mean_return=float(d["reward"][mask].sum() / n),
                        outcomes=dict(Counter(OUTCOMES[x] for x in ends[terminal])),
                        interception_frequency=float(np.sum(ends == 3) / n),
                        flight_rows=int(obs[:, 12].sum()),
                        keeper_depth_m_hist=np.histogram(
                            (1 - obs[:, 4]) * 25, bins=[0, 2, 4, 6, 8, 10, 12.5]
                        )[0].tolist(),
                        keeper_lateral_m_hist=np.histogram(
                            obs[:, 5] * 12, bins=[-12, -8, -4, 0, 4, 8, 12]
                        )[0].tolist(),
                        component_quantiles=np.quantile(
                            acts, [0, 0.25, 0.5, 0.75, 1], axis=0
                        ).tolist(),
                        component_lower_mass=np.mean(acts == -1, axis=0).tolist(),
                        component_upper_mass=np.mean(acts == 1, axis=0).tolist(),
                        norm_above_one=float(
                            np.mean(np.linalg.norm(acts.astype(float), axis=1) > 1)
                        ),
                    )
                )
    if official:
        if (
            np.sum((d["outcome"] == 3) & (d["split"] == 0))
            < thresholds["min_train_interceptions"]
        ):
            issues.append("too few training interceptions")
        if d["truncated"].any():
            issues.append(
                "technical truncation requires horizon/final-observation review"
            )
    shares = {
        name: dict(
            rows=int(np.sum(d["behavior"] == i)),
            row_share=float(np.mean(d["behavior"] == i)),
            episode_share=sum(e["behavior"] == name for e in episodes) / len(episodes),
        )
        for i, name in enumerate(BEHAVIORS)
    }
    return dict(
        official_gate_applied=official,
        issues=issues,
        strata=per_group,
        behavior_shares=shares,
        depth_edges_m=[0, 2, 4, 6, 8, 10, 12.5],
        lateral_edges_m=[-12, -8, -4, 0, 4, 8, 12],
    )


def freeze(directory, arrays, *, kind, plan, excluded, provenance):
    """Directory already exclusively claimed by caller. Publish the manifest last."""
    with (directory / "transitions.npz").open("xb") as f:
        np.savez_compressed(f, **arrays)
    episodes = validate(arrays, plan=plan, excluded=excluded)
    cfg = config()
    report = coverage(arrays, episodes, cfg, official=kind == "official")
    write_json(directory / "episodes.json", episodes)
    assignments = sorted(
        set(zip(arrays["scenario_id"].tolist(), arrays["split"].tolist()))
    )
    write_json(directory / "partition.json", assignments)
    manifest = dict(
        kind=kind,
        config_id=cfg["config_id"],
        config_sha256=file_hash(CONFIG),
        schema_version=1,
        schema=SCHEMA,
        codes=CODES,
        provenance=provenance,
        rows=len(arrays["obs"]),
        array_sha256=array_hash(arrays),
        coverage=report,
        partition_hashes={
            SPLITS[i]: array_hash(arrays, arrays["split"] == i)
            for i in np.unique(arrays["split"])
        },
        files={
            name: file_hash(directory / name)
            for name in ("transitions.npz", "episodes.json", "partition.json")
        },
    )
    write_json(directory / "manifest.json", manifest)
    return manifest


def load_frozen(directory, manifest_sha256):
    path = directory / "manifest.json"
    require(file_hash(path) == manifest_sha256, "dataset manifest hash")
    m = json.loads(path.read_text())
    require(m["config_sha256"] == file_hash(CONFIG), "offline config hash")
    for name in ("transitions.npz", "episodes.json", "partition.json"):
        require(file_hash(directory / name) == m["files"][name], f"dataset hash {name}")
    with np.load(directory / "transitions.npz", allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files}
    require(
        m["schema_version"] == 1
        and canonical(m["schema"]) == canonical(SCHEMA)
        and canonical(m["codes"]) == canonical(CODES),
        "schema version/dictionary",
    )
    episodes = validate(arrays)
    require(
        episodes == json.loads((directory / "episodes.json").read_text()),
        "episode index",
    )
    assignment = sorted(
        set(zip(arrays["scenario_id"].tolist(), arrays["split"].tolist()))
    )
    require(
        canonical(assignment)
        == canonical(json.loads((directory / "partition.json").read_text())),
        "scenario assignment",
    )
    require(array_hash(arrays) == m["array_sha256"], "dataset content hash")
    for i in np.unique(arrays["split"]):
        require(
            array_hash(arrays, arrays["split"] == i)
            == m["partition_hashes"][SPLITS[i]],
            "partition hash",
        )
    for a in arrays.values():
        a.flags.writeable = False
    return arrays, m
