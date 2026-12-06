"""Verify the published R6 bundle in a temporary directory. No simulator or model.learn."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import tarfile

from readback import audit

HERE = Path(__file__).resolve().parent


def main():
    summary = json.loads((HERE / "pilot_summary.json").read_bytes())
    registration = (HERE / "registration.json").read_bytes()
    bundle = HERE / "pilot-evidence.tar.gz"
    assert sha256(bundle.read_bytes()).hexdigest() == summary["bundle_sha256"]
    assert sha256(registration).hexdigest() == summary["complete"]["seal"]
    with TemporaryDirectory() as temp:
        root = Path(temp)
        dest = root / "results/r6_compute/registration.json"
        dest.parent.mkdir(parents=True)
        dest.write_bytes(registration)
        with tarfile.open(bundle, "r:gz") as archive:
            for m in archive:
                name = Path(m.name)
                assert (
                    m.isfile()
                    and name.parts[:2] == ("artifacts", "r6-v2")
                    and ".." not in name.parts
                )
                out = root / name
                out.parent.mkdir(parents=True, exist_ok=True)
                with out.open("xb") as f:
                    f.write(archive.extractfile(m).read())
        raw = root / "artifacts/r6-v2"
        result = audit(root)
        assert result == json.loads((raw / "independent.json").read_bytes())
        complete = json.loads((raw / "complete.json").read_bytes())
        assert (
            complete == summary["complete"]
            and complete["seal"] == result["entry"]["seal"]
        )
        assert result == summary["readback"]
        assert (
            complete["v1_s"]
            == json.loads((HERE / "launch_v1/readback.json").read_bytes())["external_s"]
        )
        assert complete["cumulative_s"] < json.loads(registration)["cumulative_wall_s"]
        print(
            f"Verified four native checkpoints, {result['train']} training transitions, "
            f"{result['eval_episodes']} evaluation encounters and {result['eval_steps']} evaluation steps."
        )
        print(
            f"Cumulative external time {complete['cumulative_s']:.3f} seconds including v1."
        )


if __name__ == "__main__":
    main()
