"""Shared receipt checks for the two frozen-policy research registrations."""
import hashlib
import math
from pathlib import Path


def validate(receipt, folder, version, stage, seal, expected, encounters, files, prior, limit):
    def require(ok, reason):
        if not ok:
            raise ValueError(reason)

    require(receipt["status"] == "passed" and receipt["stage"] == stage, "status or stage")
    require(receipt["version"] == version and receipt["registration_sha256"] == seal, "registration")
    counts = receipt["counts"]
    require(set(counts) == {"completed", "resets", "steps"} and
            all(type(x) is int for x in counts.values()), "count structure")
    require(counts["completed"] == counts["resets"] == encounters and
            encounters <= counts["steps"] <= 160 * encounters, "encounter counts")
    seconds = receipt["seconds"]
    require(type(seconds) in (int, float) and math.isfinite(seconds) and seconds > 0 and
            receipt["prior_seconds"] == prior and prior + seconds < limit, "elapsed budget")
    require(len(expected) == 6 and all(receipt[k] == expected for k in
            ("initial_state_sha256", "final_state_sha256")), "endpoint identity")
    require(set(receipt["outputs"]) == set(files), "output inventory")
    for name in files:
        actual = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        require(receipt["outputs"][name] == actual, "output identity")


def new_output(folder):
    Path(folder).mkdir(parents=True, exist_ok=False)


def guard_imports(paths):
    import sys
    from importlib.machinery import PathFinder
    roots = {"football_rl", "stable_baselines3"}
    if any(name.split(".")[0] in roots for name in sys.modules):
        raise RuntimeError("preloaded research dependency")
    allowed = {path.resolve() for path in paths.values()}

    class Guard:
        def find_spec(self, fullname, path=None, target=None):
            if fullname.split(".")[0] in roots:
                spec = PathFinder.find_spec(fullname, path, target)
                if spec is None or Path(spec.origin).resolve() not in allowed:
                    raise ImportError(fullname)
                return spec
    sys.meta_path.insert(0, Guard())
