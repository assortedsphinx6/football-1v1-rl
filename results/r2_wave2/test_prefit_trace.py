"""Two manufactured state paths; verifies possession metrics, partial steps and certificate custody."""

import gzip
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prefit
import prefit_readback as rb


def state(t, n, ball_x, keeper_x, speed, outcome="ongoing", shot=False):
    return SimpleNamespace(
        time=t,
        steps=n,
        ball=np.array([ball_x, 0.25]),
        keeper=np.array([keeper_x, 0.0]),
        keeper_v=np.array([speed, 0.0]),
        shot=shot,
        outcome=outcome,
    )


def test_frame_metric_and_bound_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(prefit, "action", lambda *args: ([0.0, 0.0], None))
    rows = []
    traces = []
    for i, released in enumerate((False, True)):
        a = state(0.0, 0, 22.0, 23.5, 0.0)
        b = state(0.05, 1, 22.4, 23.4, -2.0)
        if released:
            seq = [
                b,
                state(0.10, 2, 22.8, 23.35, -1.0),
                state(0.15, 3, 25.0, 23.35, 0.0, outcome="goal", shot=True),
            ]
        else:
            seq = [b, state(0.075, 2, 22.65, 23.32, -3.0, outcome="interception")]

        class Fixture:
            def step(self, action):
                self.state = seq.pop(0)
                return None, 0, not seq, False, dict(steps=self.state.steps)

        env = Fixture()
        env.state = a
        row, path, frames = prefit.episode(env, None, None, None, 0)
        tag = dict(sid=i, seed="a", mode="mean", rep=0)
        rows.append(dict(**row, **tag))
        traces.append(
            dict(
                **tag,
                steps=row["steps"],
                terminal_outcome=row["outcome"],
                released=released,
                frames=frames,
            )
        )
        assert (path is not None) == released
    path = tmp_path / "possession.jsonl.gz"
    with gzip.open(path, "xt") as f:
        for tr in traces:
            f.write(json.dumps(tr) + "\n")
    receipt = dict(possession_sha256=rb.sha(path.read_bytes()))
    frames, certificates = rb._check_frames(tmp_path, receipt, rows)
    assert frames == 6 and set(certificates) == {1}
    lo, hi, *_ = prefit.bounds.possession([[22.0, 0.25], [22.4, 0.25], [22.8, 0.25]])
    assert certificates[1] == (lo, hi, prefit.bounds.status(lo, hi))
    rows[0]["min_separation_m"] += 0.01
    with pytest.raises(ValueError, match="derived possession metric"):
        rb._check_frames(tmp_path, receipt, rows)
    with pytest.raises(ValueError, match="custody"):
        rb._check_frames(tmp_path, dict(possession_sha256="changed"), rows)
