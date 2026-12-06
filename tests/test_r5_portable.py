"""R5-specific fixtures. No constructed simulator and no scientific interactions."""

import json
from collections import Counter
from types import SimpleNamespace
import numpy as np
import pytest
from football_rl import offline_collect_r5 as r
from football_rl.offline_data import SCHEMA


def test_allocation_and_mutation(tmp_path):
    rows = r.allow_list()
    assert len(rows) == 1500 and len({v[0] for v in rows}) == 600
    for nested, n in [(False, 150), (True, 30)]:
        group = [v for v in rows if v[4] or not nested]
        assert Counter((b, o, s) for sid, b, o, s, _ in group) == {
            (b, o, s): n * (2 if b == 0 else 1) * (4 if s == 0 else 1) // 5
            for b in range(4)
            for o in (0, 1)
            for s in (0, 1)
        }
        for sid, b, o, s, _ in group:
            assert o == sid % 2 and r.BASE <= sid < r.BASE + 600
        assert len({(v[0], v[3]) for v in group}) == len({v[0] for v in group})
    rows[0][0] = 1000000
    path = tmp_path / "allow.json"
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="allow-list"):
        r.collect(path, tmp_path / "output")
    assert not (tmp_path / "output").exists()


class Synthetic:
    action_space = SimpleNamespace(
        contains=lambda a: a.shape == (2,) and np.max(abs(a)) <= 1
    )

    def reset(self, options):
        self.sid = options["scenario_id"]
        return np.zeros(14, np.float32), self.info(0, 0, "ongoing")

    def info(self, step, reward, outcome):
        return dict(
            scenario_id=self.sid,
            opponent_id="direct",
            steps=step,
            base_reward=reward,
            outcome=outcome,
        )

    def step(self, action):
        self.action = action.copy()
        obs = np.zeros(14, np.float32)
        obs[13] = 1
        return obs, 0, False, True, self.info(1, 0, "truncated")


def test_submitted_action_truncation_and_nested_freeze(tmp_path):
    env = Synthetic()
    plan = [[1990000000, 0, 0, 0, False], [1990000002, 0, 0, 1, True]]
    rows = []
    for ep, (sid, b, o, s, _) in enumerate(plan):
        (row,) = r.episode(env, sid, "direct", lambda obs: [1, 1])
        np.testing.assert_array_equal(row["action"], env.action)
        rows.append(
            dict(row, episode=ep, scenario_id=sid, behavior=b, opponent=o, split=s)
        )
    data = {
        k: np.array([row[k] for row in rows], dtype=dtype)
        for k, (dtype, _) in SCHEMA.items()
    }
    path = tmp_path / "data"
    sha = r.freeze(data, path, plan)
    restored = r.read(path, sha, plan)
    small = r.subset(restored, plan)
    assert small["episode"].tolist() == [0] and small["split"].tolist() == [1]
    r.check(small, plan[1:])
    data["terminated"][1] = True
    with pytest.raises(ValueError, match="end flags"):
        r.check(data, plan)
    with (path / "transitions.npz").open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="data files"):
        r.read(path, sha, plan)
