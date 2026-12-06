"""Read-only M4 checkpoint verification on the frozen demonstration observations."""
import argparse
import gzip
from hashlib import sha256
import json
import platform

import numpy as np
import torch

from football_rl.offline_data import ROOT, array_hash, config, file_hash, load_frozen, require
from football_rl.offline_learning import Learner, tensor_hash

FIT = ROOT / "results/m4_fits"
SET_SHA = "42b7dbb8e21aba94678a62b99d136b6de0ce93050f2432cf353d8839fdb663d3"
EVALUATION_SHA = "e96dc289d50ba612397c0bf33f818d16a35a57d4bc415d914b1cfd02996a2e00"
M3_EVALUATION_SHA = "a7e9c1a56650dd3da3f93c8c8afdf57ee3569e33ce15496d4cc01b3943df9a4a"
WITNESS = ROOT / "tests/fixtures/m4_prediction_witness.npz"


def check_file(path, expected):
    require(file_hash(path) == expected, f"SHA-256 mismatch: {path}")


def check_alias(root, name, expected):
    path = root / name
    if path.exists() or path.is_symlink():
        check_file(path, expected)
    if name.startswith("artifacts/m4-mixed-paired-v1/official-fits-01/"):
        archived = root / "results/m4_fits" / path.parent.name / path.name
        check_file(archived, expected)
    elif name.startswith("artifacts/m4-mixed-paired-v1/dataset-01/"):
        check_file(root / "results/m4_dataset" / path.name, expected)
    elif name == "artifacts/m3-official-v1/final-01/episodes.csv":
        ledger = gzip.decompress((root / "results/m3_final/episodes.csv.gz").read_bytes())
        require(sha256(ledger).hexdigest() == expected, "M3 uncompressed ledger")
    else:
        raise ValueError(f"Unknown private input {name}")


def deployment_inputs(root=ROOT):
    """Resolve every recorded path. Check both copies whenever a private copy exists."""
    receipt = root / "results/m4_final/evaluation.json"
    check_file(receipt, EVALUATION_SHA)
    manifest = json.loads(receipt.read_bytes())
    aliases = 0
    for name, expected in (manifest["source"] | manifest["inputs"]).items():
        path = root / name
        if not name.startswith("artifacts/"):
            check_file(path, expected)
            continue
        check_alias(root, name, expected)
        aliases += 1
    check_file(root / "results/m3_final/evaluation.json", M3_EVALUATION_SHA)
    private = root / "artifacts/m3-official-v1/final-01/evaluation.json"
    if private.exists() or private.is_symlink():
        check_file(private, M3_EVALUATION_SHA)
    return aliases


def verify(strict=False):
    torch.set_num_threads(1)
    check_file(FIT / "set.json", SET_SHA)
    fits = json.loads((FIT / "set.json").read_bytes())
    dataset = ROOT / "results/m4_dataset"
    arrays, manifest = load_frozen(dataset, fits["manifest_sha256"])
    require(manifest["array_sha256"] == fits["dataset_array_sha256"], "frozen array identity")
    require(manifest["config_sha256"] == fits["config_sha256"], "fit configuration")
    for filename, expected in fits["evidence"].items():
        check_file(FIT / filename, expected)
    # The sealed verifier remains the original-platform replay. Require its hash
    # comparisons on the producing OS/architecture, and on any requested host.
    strict |= platform.system() == "Darwin" and platform.machine() == "arm64"
    print(f"{platform.platform()}, Torch {torch.__version__}, CPU/1 thread; "
          f"mandatory original init/prediction bytes: {strict}")
    train = np.flatnonzero(arrays["split"] == 0)
    observations = torch.tensor(arrays["obs"])
    learning = config()["learning"]
    paired_init = {}
    with np.load(WITNESS, allow_pickle=False) as witnesses, torch.inference_mode():
        require(set(witnesses.files) == set(fits["runs"]), "prediction witness inventory")
        for name, files in fits["runs"].items():
            folder = FIT / name
            require({p.name for p in folder.iterdir() if p.is_file()} == set(files), f"{name} inventory")
            for filename, item in files.items():
                path = folder / filename
                require(path.stat().st_size == item["bytes"], str(path))
                check_file(path, item["sha256"])
            run = json.loads((folder / "run.json").read_bytes())
            method, seed = run["method"], run["seed"]
            model = Learner(method, seed, learning)
            init = tensor_hash(model.actor)
            require(paired_init.setdefault(seed, init) == init, f"{name} local paired initialization")
            init_exact = init == run["initial_actor_sha256"]
            rng = np.random.Generator(np.random.PCG64(48200 + seed))
            rows = rng.choice(train, (5000, 128), replace=True)
            require(sha256(rows.astype("<i8").tobytes()).hexdigest() == run["row_indices_sha256"], f"{name} minibatches")

            saved = torch.load(folder / "checkpoint.pt", weights_only=True, map_location="cpu")
            require((saved["method"], saved["seed"]) == (method, seed), f"{name} checkpoint identity")
            model.load_state_dict(saved["state"])
            require(tensor_hash(model) == run["final_model_sha256"], f"{name} model tensors")
            require(tensor_hash(model.actor) == run["final_actor_sha256"], f"{name} actor tensors")
            for key, opt in model.optimizers.items():
                opt.load_state_dict(saved["optimizers"][key])
            require(model.counters() == run["counters"], f"{name} optimizer counters")

            reference = witnesses[name]
            require(array_hash({"action": reference}) == run["prediction_sha256"], f"{name} historical prediction witness")
            actual = model.actor(observations)
            require(actual.shape == (run["reload_equal_actions"], 2) and
                    torch.isfinite(actual).all() and (actual.abs() <= 1).all(), f"{name} actions")
            predicted = actual.numpy()
            pred_exact = array_hash({"action": predicted}) == run["prediction_sha256"]
            if strict:
                require(init_exact and pred_exact, f"{name} original init/prediction byte identity")
            # Use the pinned torch.testing float32 defaults, also used by the offline tests.
            torch.testing.assert_close(actual, torch.from_numpy(reference))
            print(f"{name}: checkpoint/tensors exact; init bytes={init_exact}; "
                  f"prediction bytes={pred_exact}; rows={len(actual)}; "
                  f"max absolute action error={np.max(np.abs(predicted - reference)):.9g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-original-bytes", action="store_true",
                        help="require exact initialization and forward hashes on this host too")
    verify(parser.parse_args().require_original_bytes)
