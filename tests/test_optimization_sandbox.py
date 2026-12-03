from pathlib import Path

import numpy as np
import pytest
import torch

from football_rl import PitchConfig
from football_rl.optimization_sandbox import (
    OptimizationAudit,
    entropy_accuracy,
    resolved_config,
)
from football_rl.ppo_actions import TransformedPolicy, TransformedPPO
from football_rl.training import train_run


def test_entropy_in_tails_and_gradients_against_integration():
    audit = entropy_accuracy([-20.0, 20.0], [0.5, 1.25])
    assert max(audit["max_abs_error"].values()) < 1e-4


@pytest.mark.parametrize("condition,force_stop", [("b1", False), ("b3", True)])
def test_long_rollouts_partial_encounters_and_actual_steps(
    tmp_path, condition, force_stop
):
    torch.set_num_threads(1)
    _, _, settings, _ = resolved_config(
        Path(__file__).resolve().parents[1], condition, 17
    )
    settings.update(policy=TransformedPolicy, smoke_steps=8192)
    if force_stop:
        # Exercise the real SB3 reject-before-step branch in a validation fixture.
        settings["ppo"]["target_kl"] = 1e-10
    trace = OptimizationAudit()
    result, rows = train_run(
        settings,
        PitchConfig(**settings["pitch"]),
        "ppo",
        "smoke",
        tmp_path,
        trace=trace,
        algorithm_class=TransformedPPO,
    )
    assert [p["transitions"] for p in result["curve"]] == [0, 4096, 8192]
    train = [r for r in rows if r["bank"] == "train"]
    np.testing.assert_array_equal(
        np.cumsum([r["steps"] for r in train]), [r["transitions"] for r in train]
    )
    assert any(r["transitions"] - r["steps"] < 4096 < r["transitions"] for r in train)
    assert sum(r["steps"] for r in train) == 8192
    detail = [r for block in trace.intervals for r in block["optimization_rollouts"]]
    assert len(detail) == 4
    assert (
        sum(r["actual_steps"] for r in detail)
        == result["optimizer_steps"]["actor_value"]
    )
    assert all(r["kl_stopped"] == force_stop for r in detail)
    if force_stop:
        assert all(r["actual_steps"] < r["nominal_steps"] for r in detail)
        assert all(
            r["entropy_loss_head_grad_norm"] > 0
            and r["entropy_loss_log_sd_grad_norm"] > 0
            for r in detail
        )
    assert result["reload_equal_actions"] > 0
