"""Independent fixed-checkpoint MPS inference on the authenticated clean-clone observations."""

from contextlib import redirect_stdout
from io import StringIO
import json
import os

import numpy as np
import torch

from football_rl.qa import m4
from football_rl.offline_data import array_hash, config, load_frozen
from football_rl.offline_learning import Learner, tensor_hash


def compare():
    if (
        os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
        or not torch.backends.mps.is_available()
    ):
        raise ValueError("native MPS required")
    # Enforce every historical CPU input and original-platform byte witness first.
    with redirect_stdout(StringIO()) as cpu:
        m4.verify(strict=True)
    fits = json.loads((m4.FIT / "set.json").read_bytes())
    arrays, _ = load_frozen(m4.ROOT / "results/m4_dataset", fits["manifest_sha256"])
    obs = torch.tensor(arrays["obs"], device="mps")
    out = {}
    with np.load(m4.WITNESS, allow_pickle=False) as w, torch.inference_mode():
        for key in sorted(fits["runs"]):
            folder = m4.FIT / key
            run = json.loads((folder / "run.json").read_bytes())
            saved = torch.load(
                folder / "checkpoint.pt", weights_only=True, map_location="cpu"
            )
            model = Learner(run["method"], run["seed"], config()["learning"])
            model.load_state_dict(saved["state"])
            actor = model.actor.to("mps")
            assert tensor_hash(actor) == run["final_actor_sha256"]
            a = actor(obs).cpu()
            ref = torch.from_numpy(w[key])
            assert a.shape == ref.shape and a.isfinite().all() and (a.abs() <= 1).all()
            delta = (a - ref).double()
            out[key] = dict(
                shape=list(a.shape),
                max_abs=delta.abs().max().item(),
                rms=delta.square().mean().sqrt().item(),
                original_prediction_bytes=array_hash({"action": a.numpy()})
                == run["prediction_sha256"],
                fits_default_close=bool(
                    torch.isclose(a, ref, rtol=1.3e-6, atol=1e-5).all()
                ),
            )
            torch.testing.assert_close(a, ref)
    return dict(cpu_log=cpu.getvalue().splitlines(), mps_fallback=False, mps=out)


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
