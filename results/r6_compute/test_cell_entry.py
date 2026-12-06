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
