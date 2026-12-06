"""Write one calibration reproduction and its exact JSON differences under artifacts."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import mkdtemp


def _differences(expected, actual, path=()):
    if isinstance(expected, dict) and isinstance(actual, dict) and expected.keys() == actual.keys():
        for key in sorted(expected):
            yield from _differences(expected[key], actual[key], (*path, key))
    elif isinstance(expected, list) and isinstance(actual, list) and len(expected) == len(actual):
        for i, (left, right) in enumerate(zip(expected, actual)):
            yield from _differences(left, right, (*path, i))
    elif type(expected) is not type(actual) or expected != actual:
        yield {"path": path, "committed": expected, "reproduction": actual}


def save_comparison(repo, manifest):
    original = (repo / "results/m2_data_calibration.json").read_bytes()
    payload = (json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    differences = list(_differences(json.loads(original), json.loads(payload)))
    directory = repo / "artifacts/calibration"
    directory.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="reproduction-", dir=directory))
    (run / "m2_data_calibration.json").write_bytes(payload)
    comparison = {
        "committed_sha256": sha256(original).hexdigest(),
        "reproduction_sha256": sha256(payload).hexdigest(),
        "differences": differences,
    }
    (run / "comparison.json").write_bytes((json.dumps(comparison, indent=2) + "\n").encode("utf-8"))
    environment = sum(d["path"][:1] == ("environment",) for d in differences)
    print(f"{run.relative_to(repo)}: {environment} environment and "
          f"{len(differences) - environment} other exact JSON differences; see comparison.json.")
    return run
