"""Run from repository root. Reads saved outcomes only; no simulator imports."""

import gzip
from hashlib import sha256
import json
from pathlib import Path
from io import BytesIO
from tempfile import TemporaryDirectory

from football_rl.qa.m3_tables import compare_tables, comparison_options

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

published = Path(__file__).resolve().parent
options = comparison_options()
private = options.private
raw = Path("artifacts/m3-official-v1/final-01") if private else published
official = raw.parent / ("official-01" if private else "m3_official")
if not private:
    print("Committed ledger and manifests only. Private M3 checkpoint hashes require --private.")
approved = "26a0eca2aed8835b25ed8221d8b001e2983af5c2217872890153b092b920f09a"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def metrics(g):
    counts = g.outcome.value_counts()
    goals, saves, interceptions, misses, truncations = [
        int(counts.get(k, 0))
        for k in ["goal", "save", "interception", "miss", "truncated"]
    ]
    resolved = len(g) - truncations
    return dict(
        episodes=len(g),
        goals=goals,
        saves=saves,
        interceptions=interceptions,
        misses=misses,
        truncations=truncations,
        steps=int(g.steps.sum()),
        prevention=(saves + interceptions + misses) / resolved,
        conditional_save=saves / (saves + goals + misses),
        mean_resolved_return=(resolved - 2 * goals) / resolved,
    )


assert digest(raw / "evaluation.json") == "a7e9c1a56650dd3da3f93c8c8afdf57ee3569e33ce15496d4cc01b3943df9a4a"
manifest = read(raw / "evaluation.json")
assert (
    __debug__
    and manifest["frozen_set_sha256"] == digest(official / "set.json") == approved
)
idx = read(official / "set.json")
for name, expected in idx["runs"].items():
    path = official / name / "run.json"
    assert digest(path) == expected
    r = read(path)
    if private:
        assert digest(path.parent / r["checkpoint"]) == r["checkpoint_sha256"]
ledger = ((raw / "episodes.csv").read_bytes() if private else
          gzip.decompress((raw / "episodes.csv.gz").read_bytes()))
assert sha256(ledger).hexdigest() == manifest["ledger_sha256"]
df = pd.read_csv(BytesIO(ledger))
assert digest(official / "configuration.json") == idx["config_sha256"]
cfg = read(official / "configuration.json")
names = list(idx["runs"]) + cfg["heuristics"]
assert len(df) == 16500 and set(df.policy) == set(names) == set(manifest["metrics"])
assert not df.duplicated(["policy", "scenario_id"]).any()
assert df.base_reward.eq(df.outcome.map(cfg["reward"])).all()
assert df.outcome.isin(["save", "interception", "goal", "miss", "truncated"]).all()
assert (
    df.truncated.eq(df.outcome.eq("truncated")).all()
    and df.terminated.eq(~df.truncated).all()
)
assert df.steps.between(1, 160).all()
assert (
    df.loc[df.outcome.isin(["goal", "save"]), "shot"].all()
    and not df.loc[df.outcome.eq("interception"), "shot"].any()
)
rows = []
for name, g in df.groupby("policy"):
    assert set(g.bank) == {"final_id", "held_out"}
    for bank in ["final_id", "held_out"]:
        subset = g[g.bank == bank]
        assert sorted(subset.scenario_id) == list(range(*cfg["banks"][bank]))
        assert subset.opponent_id.eq(
            "adaptive"
            if bank == "held_out"
            else np.where(subset.scenario_id % 2, "dribbling", "direct")
        ).all()
    for opp in ["iid", "direct", "dribbling", "adaptive"]:
        s = metrics(
            g[g.bank == "final_id"] if opp == "iid" else g[g.opponent_id == opp]
        )
        assert s == manifest["metrics"][name][opp]
        rows.append(dict(policy=name, opponent=opp, **s))
summary = pd.DataFrame(rows)
with TemporaryDirectory() as scratch:
    out = Path(scratch)
    summary.to_csv(out / "policy_outcomes.csv", index=False)
    wide = summary.pivot(index="policy", columns="opponent", values="prevention")
    wide["gap_pp"] = 100 * (wide.iid - wide.adaptive)
    for n, gap in wide.gap_pp.items():
        assert np.isclose(gap, manifest["metrics"][n]["generalization_gap_pp"])
    wide.to_csv(out / "prevention.csv")
    learn = wide.loc[list(idx["runs"])].copy()
    learn["algorithm"] = learn.index.str[:3]
    stats = learn.groupby("algorithm").agg(["mean", "std"])
    stats.to_csv(out / "seed_summary.csv")
    diff = (
        learn.loc[[f"sac-s{i}" for i in range(3)]].iloc[:, :-1].values
        - learn.loc[[f"ppo-s{i}" for i in range(3)]].iloc[:, :-1].values
    )
    pd.DataFrame(diff, columns=wide.columns, index=pd.Index(range(3), name="seed")).to_csv(
        out / "paired_seeds.csv"
    )
    # Matched outcome differences with independent scenario draws within opponent.
    # IID stratifies direct/dribbling at their fixed equal weights.
    assert not df.truncated.any()
    scores = df.assign(score=df.outcome.ne("goal").astype(int)).pivot(
        index=["opponent_id", "scenario_id"], columns="policy", values="score"
    )
    contrasts = []
    for a, b in [(f"sac-s{i}", f"ppo-s{i}") for i in range(3)] + [
        (n, h) for n in idx["runs"] for h in cfg["heuristics"]
    ]:
        delta = scores[a] - scores[b]
        for opp in ["direct", "dribbling", "iid", "adaptive"]:
            groups = [
                delta.loc[k] for k in (["direct", "dribbling"] if opp == "iid" else [opp])
            ]
            mean = np.mean([g.mean() for g in groups])
            se = np.sqrt(sum(g.var(ddof=1) / len(g) for g in groups)) / len(groups)
            contrasts.append(
                dict(
                    policy=a,
                    reference=b,
                    opponent=opp,
                    delta_pp=100 * mean,
                    lower95_pp=100 * (mean - 1.96 * se),
                    upper95_pp=100 * (mean + 1.96 * se),
                )
            )
    pd.DataFrame(contrasts).to_csv(out / "paired_scenarios.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    for j, n in enumerate(names):
        ax.plot(100 * wide.loc[n, ["iid", "adaptive"]], [j, j], color=".75")
    for opp, mark, color in [("iid", "o", "#326d9e"), ("adaptive", "D", "#b05621")]:
        ax.scatter(
            100 * wide.loc[names, opp],
            range(len(names)),
            label=opp.upper(),
            marker=mark,
            color=color,
        )
    ax.set(
        yticks=range(len(names)),
        yticklabels=names,
        xlim=(0, 100),
        xlabel="Goal prevention (%)",
        title="Frozen policies on final IID and adaptive encounters",
    )
    ax.invert_yaxis()
    ax.legend(frameon=False)
    fig.savefig(out / "final_prevention.pdf", metadata={"CreationDate": None})
    print(wide.round(4), stats.round(4), manifest["evaluation_seconds"], df.steps.sum())
    by_seed = summary[summary.policy.isin(idx["runs"])].copy()
    by_seed["algorithm"] = by_seed.policy.str[:3]
    by_seed.groupby(["algorithm", "opponent"])[
        [
            "goals",
            "saves",
            "interceptions",
            "misses",
            "truncations",
            "prevention",
            "conditional_save",
        ]
    ].agg(["mean", "std"]).to_csv(out / "seed_outcomes.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 5), sharey=True, layout="constrained")
    for ax, opp in zip(axes, ["iid", "adaptive"]):
        g = summary[summary.opponent == opp].set_index("policy").loc[names]
        left = np.zeros(len(g))
        for field, color in [
            ("goals", "#b55c47"),
            ("saves", "#397999"),
            ("interceptions", "#e8b350"),
            ("misses", "#659774"),
            ("truncations", "#777777"),
        ]:
            pct = 100 * g[field] / g.episodes
            ax.barh(names, pct, left=left, color=color, label=field)
            left += pct.to_numpy()
        ax.set(xlim=(0, 100), xlabel="Encounters (%)", title=opp.upper())
    axes[0].invert_yaxis()
    axes[1].legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    fig.savefig(out / "outcome_comparison.pdf", metadata={"CreationDate": None})
    compare_tables(out, published, options.numerical)
