"""Run from the repository root with the pinned project Python (without -O)."""

from collections import Counter
from pathlib import Path
from hashlib import sha256
import gzip
import json
from io import BytesIO
from tempfile import TemporaryDirectory

from football_rl.qa.m3_tables import compare_tables, comparison_options

import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from football_rl.official import (
    checked_config,
    frozen_models,
    load_checkpoint,
    digest,
    learner_state,
)

ROOT = Path.cwd()
PUBLISHED = Path(__file__).resolve().parent
PRIVATE = Path("artifacts/m3-official-v1/official-01")
BASE = "b16aef38ce4bdbf63138b597cc0b4fbccd8ebab3"
SET = "26a0eca2aed8835b25ed8221d8b001e2983af5c2217872890153b092b920f09a"
CFG = "ad054ab63c9de8fc16b48281a61e4786447e6248c821c9b41655764d706d6644"
ticks = list(range(0, 204801, 20480))


def read(path):
    return json.loads(path.read_text())


def summary(frame):
    counts = frame.outcome.value_counts()
    g, s, i, m, t = (
        int(counts.get(k, 0))
        for k in ["goal", "save", "interception", "miss", "truncated"]
    )
    return dict(
        episodes=len(frame),
        goals=g,
        saves=s,
        interceptions=i,
        misses=m,
        truncations=t,
        steps=int(frame.steps.sum()),
        prevention=(s + i + m) / (g + s + i + m),
        conditional_save=s / (g + s + m),
        mean_resolved_return=(s + i + m - g) / (g + s + i + m),
    )


options = comparison_options()
private = options.private
DATA = PRIVATE if private else PUBLISHED
assert (
    __debug__
    and digest(DATA / "set.json") == SET
    and digest(ROOT / "configs/m3_official.json") == CFG
)
assert read(DATA / "provenance.json")["git_commit"] == BASE
cfg = checked_config(ROOT)
torch.set_num_threads(1)
idx = read(DATA / "set.json")
assert digest(DATA / "provenance.json") == idx["provenance_sha256"]
assert digest(DATA / "configuration.json") == idx["config_sha256"] == CFG
assert read(DATA / "configuration.json") == cfg
for filename, expected in read(DATA / "provenance.json")["source_sha256"].items():
    assert digest(ROOT / filename) == expected, filename
models = frozen_models(ROOT, cfg, DATA) if private else {}
if not private:
    print("Committed ledgers and manifests only. Private M3 checkpoint reload requires --private.")
curves, runs, streams, end_sac = [], [], {}, {}
for name, run_hash in idx["runs"].items():
    folder = DATA / name
    assert digest(folder / "run.json") == run_hash
    run = read(folder / "run.json")
    algo, seed = run["algorithm"], run["policy_seed"]
    stream = run["scenario_stream_seed"]
    ledger = ((folder / "episodes.csv").read_bytes() if private else
              gzip.decompress((folder / "episodes.csv.gz").read_bytes()))
    assert sha256(ledger).hexdigest() == run["ledger_sha256"]
    # Preserve the recorded decimal tokens in the numerical-mode example table.
    # Windows and macOS pandas parsers can render the same archived input differently.
    event_fields = ("time", "event_fraction", "ball_x", "ball_y", "keeper_distance")
    types = dict.fromkeys(event_fields, str) if options.numerical else None
    frame = pd.read_csv(BytesIO(ledger), dtype=types)
    assert frame.run_id.eq(run["run_id"]).all() and set(frame.bank) == {
        "development",
        "train",
    }
    assert frame.opponent_id.eq(
        np.where(frame.scenario_id % 2, "dribbling", "direct")
    ).all()
    assert frame.base_reward.eq(frame.outcome.map(cfg["reward"])).all()
    assert frame.truncated.eq(frame.outcome.eq("truncated")).all()
    assert frame.terminated.eq(~frame.outcome.isin(["truncated", "ongoing"])).all()
    assert (frame.steps.between(1, 160)).all()
    assert not frame.loc[frame.outcome.eq("interception"), "shot"].any()
    assert frame.loc[frame.outcome.isin(["save", "goal"]), "shot"].all()
    train = frame[frame.bank == "train"]
    ids = train.scenario_id.tolist()
    streams[name] = ids
    assert (
        ids
        == np.random.default_rng(stream)
        .integers(*cfg["banks"]["train"], len(ids))
        .tolist()
    )
    assert (
        train.transitions.tolist() == train.steps.cumsum().tolist()
        and train.steps.sum() == 204800
    )
    assert (
        "ongoing" not in train.outcome.iloc[:-1].values
        and train.outcome.ne("ongoing").sum() == run["completed_episodes"]
    )
    assert train.outcome.value_counts().to_dict() == run["training_outcomes"]
    assert {str(k): n for k, n in Counter(ids).items() if n > 1} == run[
        "repeated_training_ids"
    ]
    dev = frame[frame.bank == "development"]
    assert len(dev) == 1100 and dev.outcome.ne("ongoing").all()
    assert (
        [p["transitions"] for p in run["curve"]]
        == ticks
        == [p["transitions"] for p in run["audit"]]
    )
    for p in run["curve"]:
        group = dev[dev.transitions == p["transitions"]]
        assert group.scenario_id.tolist() == list(range(*cfg["banks"]["development"]))
        for opponent in ("all", "direct", "dribbling"):
            stats = summary(
                group if opponent == "all" else group[group.opponent_id == opponent]
            )
            assert stats == p["development"][opponent]
            curves.append(
                dict(
                    algorithm=algo,
                    seed=seed,
                    transitions=p["transitions"],
                    opponent=opponent,
                    **stats,
                )
            )
    if algo == "sac":
        end_sac[seed] = group.set_index("scenario_id")
    clocks = [p["training_seconds"] for p in run["curve"]]
    assert (
        clocks[0] == 0
        and np.all(np.diff(clocks) > 0)
        and clocks[-1] == run["training_seconds"]
    )
    assert np.isclose(
        sum(p["evaluation_seconds"] for p in run["curve"]), run["evaluation_seconds"]
    )
    assert np.isclose(204800 / clocks[-1], run["transitions_per_second"])
    counts = run["optimizer_steps"]
    assert (
        counts == run["reloaded_optimizer_steps"] == run["curve"][-1]["optimizer_steps"]
    )
    if algo == "ppo":
        assert [p["optimizer_steps"].get("actor_value", 0) for p in run["curve"]] == [
            800 * k for k in range(11)
        ]
    if algo == "sac":
        assert all(
            p["optimizer_steps"] == {k: p["transitions"] - 512 for k in counts}
            for p in run["curve"][1:]
        )
    if private:
        model = models[name]
        assert model._n_updates == run["sb3_n_updates"]
        assert learner_state(model) == run["reloaded_parameters_sha256"]
        # Deterministic static Box probes. SB3 omits environment observations on load by default.
        other = load_checkpoint(type(model), folder / run["checkpoint"], "cpu")
        space = model.observation_space
        probes = (
            np.random.default_rng(991)
            .uniform(space.low, space.high, (128, *space.shape))
            .astype(space.dtype)
        )
        actions = model.predict(probes, deterministic=True)[0]
        assert all(model.action_space.contains(a) for a in actions)
        np.testing.assert_array_equal(actions, other.predict(probes, deterministic=True)[0])
    runs.append(
        dict(
            algorithm=algo,
            seed=seed,
            stream=stream,
            completed=run["completed_episodes"],
            partial_steps=(
                int(train.steps.iloc[-1]) if train.outcome.iloc[-1] == "ongoing" else 0
            ),
            training_seconds=clocks[-1],
            evaluation_seconds=run["evaluation_seconds"],
            throughput=run["transitions_per_second"],
            **counts,
            sb3_updates=run["sb3_n_updates"],
            recorded_parity_actions=run["reload_equal_actions"],
            checkpoint=(PRIVATE / name / run["checkpoint"]).as_posix(),
            checkpoint_sha256=run["checkpoint_sha256"],
        )
    )

overlaps = read(DATA / "set.json")["training_overlaps"]
assert len({tuple(sorted(x["runs"])) for x in overlaps}) == 15
for row in overlaps:
    a, b = row["runs"]
    left, right = streams[a], streams[b]
    common = set(left) & set(right)
    paired = a[-1] == b[-1]
    assert row["paired"] == paired and len(common) == row["shared_unique_ids"]
    assert row["unexpected_shared_ids"] == ([] if paired else sorted(common))
    if paired:
        n = min(len(left), len(right))
        assert left[:n] == right[:n]

with TemporaryDirectory() as scratch:
    OUT = Path(scratch)
    curves = pd.DataFrame(curves)
    curves.to_csv(OUT / "curves.csv", index=False)
    keys = ["algorithm", "opponent", "transitions"]
    metrics = [
        "prevention",
        "conditional_save",
        "goals",
        "saves",
        "interceptions",
        "misses",
        "truncations",
    ]
    agg = curves.groupby(keys)[metrics].agg(["mean", "std"])
    agg.columns = ["_".join(c) for c in agg.columns]
    agg.to_csv(OUT / "curves_mean_sd.csv")
    endpoints = curves[curves.transitions == ticks[-1]].copy()
    auc = (
        curves.groupby(["algorithm", "seed", "opponent"])
        .apply(
            lambda g: np.trapezoid(g.prevention, g.transitions) / ticks[-1],
            include_groups=False,
        )
        .rename("auc")
    )
    endpoints = endpoints.join(auc, on=["algorithm", "seed", "opponent"])
    endpoints.to_csv(OUT / "endpoints.csv", index=False)
    paired = endpoints.set_index(["algorithm", "seed", "opponent"])
    (paired.loc["sac", metrics + ["auc"]] - paired.loc["ppo", metrics + ["auc"]]).to_csv(
        OUT / "paired_sac_minus_ppo.csv"
    )
    pd.DataFrame(runs).to_csv(OUT / "runs.csv", index=False)
    base = read(Path("results/m2_readiness.json"))["baselines"]
    historical = pd.read_csv("results/m2_episodes.csv")
    for name, groups in base.items():
        hist = historical[(historical.run_id == name) & (historical.bank == "development")]
        assert sorted(hist.scenario_id) == list(range(*cfg["banks"]["development"]))
        assert summary(hist) == groups["all"]
    baseline = pd.DataFrame(
        [dict(policy=n, opponent=o, **s) for n, g in base.items() for o, s in g.items()]
    )
    baseline.to_csv(OUT / "historical_heuristics.csv", index=False)
    inter = end_sac[1].query("outcome=='interception'").copy()
    for seed in (0, 2):
        inter[f"sac_s{seed}_outcome"] = end_sac[seed].outcome
    inter.to_csv(OUT / "sac_s1_interceptions.csv", lineterminator="\n")
    colors = {"ppo": "#27668c", "sac": "#bf551f"}
    fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
    for algo, color in colors.items():
        g = curves.query("opponent=='all' and algorithm==@algo")
        for _, s in g.groupby("seed"):
            ax.plot(s.transitions / 1000, s.prevention * 100, color=color, alpha=0.36, lw=1)
        mean = g.groupby("transitions").prevention.mean()
        ax.plot(
            mean.index / 1000, mean * 100, color=color, lw=2.6, label=algo.upper() + " mean"
        )
    ax.axhline(81, ls=":", color=".35", label="Historical greedy")
    ax.set(
        xlabel="Training transitions (thousands)",
        ylabel="Development prevention (%)",
        ylim=(0, 100),
        title="Development learning curves · three seeds per learner",
    )
    ax.legend(frameon=False, ncol=3)
    fig.savefig(OUT / "learning_curves.pdf", metadata={"CreationDate": None})
    fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
    for i, (algo, color) in enumerate(colors.items()):
        for j, opp in enumerate(["all", "direct", "dribbling"]):
            y = endpoints.query("algorithm==@algo and opponent==@opp").prevention * 100
            x = j + (i - 0.5) * 0.26
            ax.scatter(x + np.array([-0.03, 0, 0.03]), y, color=color, s=20)
            ax.errorbar(
                x,
                y.mean(),
                yerr=y.std(),
                fmt="_",
                capsize=5,
                color=color,
                label=algo.upper() if j == 0 else None,
            )
    ax.set(
        xticks=range(3),
        xticklabels=["All", "Direct", "Dribbling"],
        ylim=(0, 100),
        ylabel="Development prevention (%)",
        title="Fixed endpoint · individual seeds and mean ± sample SD",
    )
    ax.legend(frameon=False)
    fig.savefig(OUT / "endpoint_comparison.pdf", metadata={"CreationDate": None})
    compare_tables(OUT, PUBLISHED, options.numerical)
