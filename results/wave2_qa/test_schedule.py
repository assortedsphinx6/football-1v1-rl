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
