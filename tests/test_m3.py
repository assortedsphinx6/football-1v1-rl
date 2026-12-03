"""M3 configuration lineage, evaluation isolation and fail-closed execution modes."""

from copy import deepcopy
from pathlib import Path
import random

import numpy as np
import pytest
import torch

from football_rl import official as m3
from football_rl.env import FootballEnv
from football_rl.ppo_actions import TransformedPolicy
from football_rl.training import check_reload, keeper_factories, load_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def test_recipe_lineage_and_environment():
    cfg = m3.checked_config(ROOT)
    for seed in (17, 23):
        archive = m3.read_json(
            ROOT
            / f"results/m2_optimization_sandbox/m2-optimization-v1-b3-ppo-extended-s{seed}.json"
        )
        assert archive["policy_class"] == cfg["algorithms"]["ppo"]["policy"]
        assert archive["variant"] == "a2" and archive["reward"] == "sparse"
        assert {**archive["config"]["ppo"], "use_sde": False} == cfg["ppo"]
        assert archive["config"]["pitch"] == cfg["pitch"]
    sac = m3.read_json(
        ROOT
        / "results/m2_reward_sandbox/m2-sparse-replication-v1-sac-extended-s23.json"
    )
    historical = sac["config"]["sac"]
    assert sac["condition"] == "sparse"
    historical["use_sde"] = historical["policy_kwargs"].pop("use_sde")
    assert historical == cfg["sac"]
    env = FootballEnv(m3.PitchConfig(**cfg["pitch"]), bank="train")
    assert (
        list(keeper_factories(env.config, cfg["random_keeper_seed"]))
        == cfg["heuristics"]
    )
    assert cfg["random_keeper_seed"] == 3901
    assert cfg["training_mixture"] == {opponent: 0.5 for opponent in m3.TRAIN_OPPONENTS}
    assert len(m3.BANKS["train"]) % 2 == 0
    assert cfg["observation"]["fields"] == [
        f"{entity}_{field}"
        for entity in ("attacker", "keeper", "ball")
        for field in ("x", "y", "vx", "vy")
    ] + ["shot_phase", "elapsed_time"]
    np.testing.assert_array_equal(env.scales, cfg["observation"]["scales"])
    assert str(env.observation_space.dtype) == cfg["observation"]["dtype"]
    for limit in ("low", "high"):
        np.testing.assert_array_equal(
            getattr(env.observation_space, limit), cfg["observation"][limit]
        )
        assert (getattr(env.action_space, limit) == cfg["action"][limit]).all()
    assert list(env.action_space.shape) == cfg["action"]["shape"]
    assert str(env.action_space.dtype) == cfg["action"]["dtype"]


@pytest.mark.parametrize("algo", ["ppo", "sac"])
def test_initialization_reload_and_rng_guard(tmp_path, algo):
    cfg = m3.checked_config(ROOT)
    cls = m3.MODELS[algo]
    seed = 77  # Untrained regression fixture outside official and smoke streams.
    model = cls(
        TransformedPolicy if algo == "ppo" else "MlpPolicy",
        FootballEnv(bank="train"),
        seed=seed,
        device="cpu",
        **deepcopy(cfg[algo]),
    )
    model.get_env().seed(78)
    trace = m3.OfficialTrace(cfg, algo, seed)
    with trace.evaluation_guard(model, 0):
        path = tmp_path / "initial.zip"
        model.save(path)
        restored = load_checkpoint(cls, path, "cpu")
        m3.verify_model(restored, cfg, algo, seed, 0)
        assert m3.learner_state(model) == m3.learner_state(restored)
        assert check_reload(model, restored, m3.PitchConfig()) > 0
    with pytest.raises(ValueError, match="RNG"), trace.evaluation_guard(model, 0):
        random.random()
    with (
        pytest.raises(ValueError, match="parameters"),
        trace.evaluation_guard(model, 0),
        torch.no_grad(),
    ):
        next(model.policy.parameters()).add_(1)
    model.get_env().close()


def test_default_and_existing_output_cannot_start_training(tmp_path, monkeypatch):
    monkeypatch.setattr(m3, "train_cell", lambda *a: pytest.fail("unexpected training"))
    m3.main([])
    with pytest.raises(FileExistsError):
        m3.main(["preflight", "--output", str(tmp_path)])


@pytest.mark.parametrize("stage,run_count", [("preflight", 2), ("official", 5)])
def test_final_rejects_nonofficial_or_incomplete_set_before_evaluation(
    tmp_path, monkeypatch, stage, run_count
):
    monkeypatch.setattr(
        m3, "evaluate", lambda *a, **kw: pytest.fail("unexpected scenario access")
    )
    cfg = m3.checked_config(ROOT)
    source = m3.provenance(ROOT)
    m3.write_json(tmp_path / "configuration.json", cfg)
    m3.write_json(tmp_path / "provenance.json", source)
    names = [
        f"{algo}-s{seed}"
        for seed, _ in cfg["official"]["seed_pairs"]
        for algo in m3.MODELS
    ]
    m3.write_json(
        tmp_path / "set.json",
        dict(
            stage=stage,
            config_id=cfg["config_id"],
            config_sha256=source["config_sha256"],
            provenance_sha256=m3.digest(tmp_path / "provenance.json"),
            runs=dict.fromkeys(names[:run_count], "placeholder"),
        ),
    )
    with pytest.raises(ValueError, match="frozen official|six-checkpoint"):
        m3.final_evaluation(
            ROOT, cfg, tmp_path, tmp_path / "final", m3.digest(tmp_path / "set.json")
        )
    assert not (tmp_path / "final").exists()
