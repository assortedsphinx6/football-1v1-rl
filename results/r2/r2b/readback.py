"""Static R2b readback. Reads numeric arrays and Adam state without constructing a model."""

import argparse
import csv
import hashlib
import io
import json
import os
import zipfile
from pathlib import Path

for var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[var] = "1"
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARCHIVE_SHA = "b4159845116bf293f5de801296a717a96ca08bd95f4fc5c401cbeab357b8dd95"
HASHES = {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    HASHES[str(path.relative_to(ROOT))] = sha(path)
    return json.loads(path.read_bytes())


def describe(x):
    return dict(
        mean=float(np.mean(x)),
        min=float(np.min(x)),
        max=float(np.max(x)),
        last=float(x[-1]),
    )


def adam_step(path, expected, steps):
    digest = sha(path)
    assert digest == expected
    with zipfile.ZipFile(path) as archive:
        assert "rollout_buffer.pth" not in archive.namelist()
        state = torch.load(
            io.BytesIO(archive.read("policy.optimizer.pth")),
            map_location="cpu",
            weights_only=True,
        )
        policy = torch.load(
            io.BytesIO(archive.read("policy.pth")),
            map_location="cpu",
            weights_only=True,
        )
    assert len(state["param_groups"]) == 1
    group = state["param_groups"][0]
    assert not group["amsgrad"] and group["weight_decay"] == 0 and not group["maximize"]
    b1, b2 = group["betas"]
    sums = {"actor": 0.0, "value": 0.0}
    for idx, (name, parameter) in zip(group["params"], policy.items(), strict=True):
        item = state["state"][idx]
        assert int(item["step"]) == steps and item["exp_avg"].shape == parameter.shape
        if name.startswith(("value_net.", "mlp_extractor.value_net.")):
            part = "value"
        else:
            assert name == "log_std" or name.startswith(
                ("action_net.", "mlp_extractor.policy_net.")
            )
            part = "actor"
        m = item["exp_avg"].double().numpy() / (1 - b1**steps)
        v = item["exp_avg_sq"].double().numpy() / (1 - b2**steps)
        delta = group["lr"] * m / (np.sqrt(v) + group["eps"])
        sums[part] += float(delta.ravel() @ delta.ravel())
    return dict(
        checkpoint_sha256=digest,
        joint_l2=sum(sums.values()) ** 0.5,
        actor_l2=sums["actor"] ** 0.5,
        value_l2=sums["value"] ** 0.5,
    )


def history(path, artifacts):
    data = read(path)
    r = data.get("result", data)
    rows = [row["diagnostics"] for row in r["curve"] if row["transitions"]]
    audits = [
        a for block in r.get("buffer_audit", []) for a in block["optimization_rollouts"]
    ]
    steps = r["optimizer_steps"]["actor_value"]
    matches = list(artifacts.glob("**/" + r["checkpoint"]))
    assert matches
    out = dict(
        seed=r.get("policy_seed", int(r["run_id"].split("-s")[-1])),
        logged_checkpoints=len(rows),
        optimizer_steps=steps,
        endpoint_prevention=r["curve"][-1]["development"]["all"]["prevention"],
        final_adam_step=adam_step(matches[0], r["checkpoint_sha256"], steps),
        series={
            k: describe([row[k] for row in rows])
            for k in (
                "clip_fraction",
                "approx_kl",
                "explained_variance",
                "policy_gradient_loss",
                "value_loss",
            )
        },
    )
    if audits:
        assert sum(a["actual_steps"] for a in audits) == steps
        out.update(
            rollouts=len(audits),
            kl_stops=sum(a["kl_stopped"] for a in audits),
            peak_preupdate_ratio_error=max(
                a["max_preupdate_ratio_error"] for a in r["buffer_audit"]
            ),
            first_training_interception=r["first_training_interception"],
        )
        for k in ("entropy_loss_head_grad_norm", "entropy_loss_log_sd_grad_norm"):
            if k in audits[0]:
                out[k] = describe([a[k] for a in audits])
    return out


def gae(z, seed):
    path = f"frozen_gae/a2-sparse-{seed}-frozen-experience.npz"
    with np.load(io.BytesIO(z.read(path)), allow_pickle=False) as a:
        pre = ~a["phase_before"]
        assert sum(a["terminated"]) == 512 and not np.any(a["truncated"])
        y, v = a["return_target"], a["value"]
        ev = {
            part: float(1 - (y[mask] - v[mask]).var() / y[mask].var())
            for part, mask in (("pre", pre), ("flight", ~pre))
        }
        grads = (
            "gradient__rollout_boundary__aggregate__minibatch__all_actor_parameters__"
        )
        overall = a[grads + "all"]
        possession = a[grads + "pre_release"] * pre.mean()
        flight = a[grads + "flight"] * (~pre).mean()
        np.testing.assert_allclose(overall, possession + flight, atol=1e-12)
        mc = overall[-1]
        measures = {}
        for idx, lam in enumerate((0.95, 0.98, 1.0)):
            adv = a[f"rollout_boundary__raw__{lam}"]
            # Independently reconstruct every rollout-bounded residual from observation values and rewards.
            delta = a["reward"] + 0.99 * (~a["terminated"]) * a["next_value"] - v
            a_done = a["terminated"] | a["truncated"]
            carry = 0.0
            for t in reversed(range(len(v))):
                if (t + 1) % 128 == 0 or a_done[t]:
                    carry = 0.0
                carry = delta[t] + 0.99 * lam * carry
                if abs(adv[t] - carry) > 4e-6:
                    raise ValueError("historical GAE boundary mismatch")
            g = overall[idx]
            cosine = lambda x, y: float(
                (x @ y) / (np.linalg.norm(x) * np.linalg.norm(y))
            )
            measures[str(lam)] = dict(
                pre_adv_mc_sign_agreement=float(
                    np.mean(np.sign(adv[pre]) == np.sign((y - v)[pre]))
                ),
                actor_gradient_norm=float(np.linalg.norm(g)),
                cosine_mc=cosine(g, mc),
                pre_cosine_mc=cosine(possession[idx], possession[-1]),
                pre_signed_projection=float(possession[idx] @ g / (g @ g)),
                raw_pre_adv_positive=float(np.mean(adv[pre] > 0)),
                median_steps_remaining_pre=float(np.median(a["steps_remaining"][pre])),
            )
        return dict(
            rows=len(v), pre_rows=int(pre.sum()), ev=ev, lambda_sensitivity=measures
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifacts", type=Path, default=ROOT.parent / "football-1v1-rl/artifacts"
    )
    parser.add_argument(
        "--diagnostics",
        type=Path,
        default=ROOT.parent / "independent-ppo-diagnostics-18b8708.zip",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    paths = sorted(
        (ROOT / "results/m2_optimization_sandbox").glob("*-extended-s*.json")
    )
    paths += sorted((ROOT / "results/m3_official").glob("ppo-s*/run.json"))
    historical = {str(p.relative_to(ROOT)): history(p, args.artifacts) for p in paths}
    assert len(historical) == 11 and sha(args.diagnostics) == ARCHIVE_SHA
    with zipfile.ZipFile(args.diagnostics) as z:
        frozen = {seed: gae(z, seed) for seed in (17, 23)}
    gates = ROOT / "results/m3_failure_modes"
    b1 = gates / "gate_b1/outputs/gradients.csv"
    b2 = gates / "gate_b2/outputs/action_phase.csv"
    for path in (b1, b2):
        HASHES[str(path.relative_to(ROOT))] = sha(path)
    with b1.open() as f:
        rotations = {
            r["endpoint"]: float(np.rad2deg(np.arccos(float(r["cosine"]))))
            for r in csv.DictReader(f)
            if r["group"] == "all"
        }
    with b2.open() as f:
        commands = {
            r["endpoint"]: float(r["mean"])
            for r in csv.DictReader(f)
            if r["mode"] == "deterministic"
            and r["group"] == "phase0"
            and r["metric"] == "closing_mps"
            and r["endpoint"].startswith("ppo")
        }
    assert len(rotations) == len(commands) == 3
    print(
        json.dumps(
            dict(
                historical=historical,
                frozen_gae=frozen,
                iql_weight_rotation_deg=rotations,
                ppo_deterministic_pre_release_closing_command_mps=commands,
                source_sha256=HASHES,
                independent_diagnostic_archive_sha256=ARCHIVE_SHA,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
