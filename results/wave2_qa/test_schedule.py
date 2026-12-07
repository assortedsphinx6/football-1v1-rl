from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import pytest
import schedule as q


def contender(path):
    q.STATE = Path(path)
    with q.transaction():
        if q.active(q.events()):
            return False
        q.append("acquire", job="fixture", claim="one", owner=q.ident(os.getpid()))
        return True


def test_concurrent_crash_retains_claim(tmp_path, monkeypatch):
    monkeypatch.setattr(q, "STATE", tmp_path)
    (tmp_path / "events").mkdir()
    with ProcessPoolExecutor(
        4, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        assert sum(pool.map(contender, [str(tmp_path)] * 8)) == 1
    assert q.active(q.events()) == {"one"}
    with pytest.raises(ValueError, match="unreleased"):
        q.run("r4-cross")
    with pytest.raises(ValueError, match="unowned"):
        q.enter("wrong")
    with q.transaction():
        q.append("release", claim="one", lane="short", elapsed_s=1)
    assert not q.active(q.events())
    p = tmp_path / "events/00000001.json"
    p.write_text(p.read_text() + " ")
    with pytest.raises(ValueError, match="hash mismatch"):
        q.events()


def test_ready_order_and_consumption():
    rows = [
        dict(kind="grant", job=k) for k in ("r2c", "r5-offline", "r4-cross", "r2-ppo")
    ]
    assert [r["job"] for r in q.ready(rows)] == [
        "r4-cross",
        "r2-ppo",
        "r5-offline",
        "r2c",
    ]
    rows.append(dict(kind="acquire", claim="old", job="r4-cross"))
    assert q.ready(rows)[0]["job"] == "r2-ppo"


def test_dependent_ranking_needs_two_saved_verifications():
    rows = [dict(kind="grant", job="r5-ranking")]
    assert not q.ready(rows)
    rows.extend(
        dict(kind="release", job=job) for job in ("joint-ranking", "r5-offline")
    )
    assert not q.ready(rows)
    rows.append(dict(kind="verified", job="joint-ranking"))
    assert not q.ready(rows)
    rows.append(dict(kind="verified", job="r5-offline"))
    assert q.ready(rows) == rows[:1]


def test_long_sac_cannot_use_short_queue():
    assert "r2-sac-long" not in q.SHORT_CAPS
    latest = q.SAC_CUTOFF - 10800
    window = q.sac_window(
        [dict(kind="release", lane="short", elapsed_s=9000)], latest, "owner"
    )
    assert window["budget_s"] == 10800 and window["end"] == q.SAC_CUTOFF
    assert window["lane"] == "protected-sac"
    with pytest.raises(ValueError, match="cannot fit"):
        q.sac_window([], latest + 0.001, "owner")
    with pytest.raises(ValueError, match="uncertain"):
        q.sac_window([dict(kind="window", **window)], latest, "owner")
    assert sum(q.SHORT_CAPS.values()) == 7380
