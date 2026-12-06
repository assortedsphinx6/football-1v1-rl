"""Test the native cell entry without constructing a simulator or training."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import pilot


@pytest.mark.parametrize("name", ["ppo", "sac"])
def test_new_cell_uses_existing_volume(tmp_path, name):
    spec = json.loads((pilot.HERE / "registration.json").read_bytes())
    cfg = pilot.checked_config(pilot.ROOT)
    path = tmp_path / name

    class StopBeforeSimulation(Exception):
        pass

    def stop(*args, journal):
        journal.close()
        raise StopBeforeSimulation

    with patch.object(pilot, "PilotEnv", side_effect=stop):
        with pytest.raises(StopBeforeSimulation):
            pilot.cell(name, spec, {}, cfg, path)
        assert list(path.iterdir()) == [path / "training_resets.jsonl"]
        assert (path / "training_resets.jsonl").read_bytes() == b""
        with pytest.raises(FileExistsError):
            pilot.cell(name, spec, {}, cfg, path)


def test_disk_floor_stops_before_claim(tmp_path):
    spec = json.loads((pilot.HERE / "registration.json").read_bytes())
    path = tmp_path / "ppo"
    with patch.object(
        pilot.psutil, "disk_usage", return_value=SimpleNamespace(free=0)
    ) as disk:
        with pytest.raises(ValueError, match="cell resources"):
            pilot.cell("ppo", spec, {}, {}, path)
    disk.assert_called_once_with(str(tmp_path))
    assert not path.exists()


@pytest.mark.parametrize("name", ["ppo", "sac"])
def test_cell_files_and_readback_without_interactions(tmp_path, name):
    """Exercise receipt, checkpoint and reload paths using manufactured counters and rows."""
    import numpy as np

    spec = dict(
        steps=4096, train=[10, 20], stream_seed=3, policy_seed=4, ram_min=1, disk_min=1
    )
    cfg = pilot.checked_config(pilot.ROOT)
    assignment = dict(backend="cpu", eval=[20, 52])

    # The real model is built and checkpointed; its learning and simulation are blocked.
    def synthetic_learn(model, steps):
        env = model.get_env().envs[0].unwrapped
        env.total = steps
        env.starts = np.random.default_rng(3).integers(10, 20, 2).tolist()
        model.num_timesteps = steps

    def synthetic_encounter(env, policy, sid):
        env.total += 1
        env.starts.append(sid)
        env.ends.append([sid, env.total, 1, "goal"])
        return SimpleNamespace(info=dict(scenario_id=sid, steps=1, outcome="goal"))

    from contextlib import ExitStack

    with ExitStack() as guards:
        for method in ("reset", "step"):
            guards.enter_context(
                patch.object(
                    pilot.science.FootballEnv, method, side_effect=AssertionError
                )
            )
        guards.enter_context(patch.object(pilot.MODELS[name], "learn", synthetic_learn))
        guards.enter_context(patch.object(pilot, "rollout", synthetic_encounter))
        manufactured = (
            {"actor_value": 1}
            if name == "ppo"
            else dict.fromkeys(("actor", "twin_critic", "temperature"), 3584)
        )
        guards.enter_context(
            patch.object(pilot, "optimizer_counts", return_value=manufactured)
        )
        receipt = pilot.cell(name, spec, assignment, cfg, tmp_path / name)
    assert receipt["introduction_state"] == receipt["final_state"]
    assert receipt["eval_steps"] == 32
    assert (tmp_path / name / "training_resets.jsonl").read_bytes() == b""
    assert (tmp_path / name / "evaluation_resets.jsonl").read_bytes() == b""
    assert json.loads((tmp_path / name / "receipt.json").read_bytes()) == receipt
