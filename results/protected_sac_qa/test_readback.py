"""Negative controls for saved terminal assignments and endpoint custody."""

import hashlib
import json

import pytest
import torch

import readback as qa


def test_evaluation_census_rejects_duplicate_start(tmp_path):
    path = tmp_path / "102400-fresh.jsonl"
    rows = [[11, 2, "save", 0.1, -0.5, 0], [12, 3, "goal", 0.2, 0, 0.1]]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    flags, steps = qa.evaluate_file(tmp_path, 102400, "fresh", [11, 13])
    assert flags.tolist() == [[0, 1, 1], [0, 0, 0]] and steps == 5
    rows[1][0] = 11
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="evaluation assignments"):
        qa.evaluate_file(tmp_path, 102400, "fresh", [11, 13])


def test_rehashed_changed_actor_fails_tensor_identity(tmp_path):
    path = tmp_path / "actor.pt"
    actor = {"weight": torch.tensor([1.0])}
    torch.save(actor, path)
    tensor_sha = hashlib.sha256(actor["weight"].numpy().tobytes()).hexdigest()
    witness = dict(
        actor_sha=qa.sha(path),
        actor_tensor_sha=tensor_sha,
        monitor=dict(actor_sha256=tensor_sha),
    )
    assert torch.equal(qa.actor_state(path, witness)["weight"], actor["weight"])
    torch.save({"weight": torch.tensor([-1.0])}, path)
    witness["actor_sha"] = qa.sha(path)
    with pytest.raises(ValueError, match="actor tensor identity"):
        qa.actor_state(path, witness)
