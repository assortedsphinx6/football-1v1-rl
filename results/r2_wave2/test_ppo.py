"""Bounded B3 fixtures. No FootballEnv reset, simulator transition, or online fit."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ppo


def test_ppo_prefit_likelihood_and_optimizer_isolation():
    cfg = ppo.read(ppo.CONFIG)
    env = ppo.FootballEnv(ppo.PitchConfig(**cfg["pitch"]))
    rng = np.random.default_rng(7321)
    observations = torch.tensor(
        rng.uniform(env.observation_space.low, env.observation_space.high, (13, 14)),
        dtype=torch.float32,
    )
    actions = torch.tensor(rng.uniform(-1, 1, (13, 2)), dtype=torch.float32)
    actions[:2, :] = torch.tensor([[-1.0, 1.0], [1.0, -1.0]])
    with patch.object(env, "reset", side_effect=AssertionError("forbidden reset")):
        model = ppo.TransformedPPO(
            ppo.TransformedPolicy, env, seed=1729, device="cpu", **cfg["ppo"]
        )
        policy = model.policy
        pre = ppo.learner_state(model)
        r = ppo.rng_state(model)
        critic = policy.predict_values(observations).detach().clone()
        s0 = policy.log_std.detach().clone()
        identity = ppo.prefit(policy, None, None, 42, 0)
        assert pre == ppo.learner_state(model)
        witness = ppo.prefit(policy, observations, actions, 42, 2)
        assert witness["supervised_row_draws"] == 256 and not policy.optimizer.state
        assert ppo.rng_state(model) == r and ppo.learner_state(model) != pre
        assert (
            witness["actor"] == identity["actor"]
            and witness["postfit_actor"] != identity["actor"]
        )
        with torch.no_grad():
            torch.testing.assert_close(policy.log_std, s0, rtol=0, atol=0)
            torch.testing.assert_close(
                policy.predict_values(observations), critic, rtol=0, atol=0
            )
            dist = policy.get_distribution(observations)
            np.testing.assert_array_equal(
                model.predict(observations.numpy(), deterministic=True)[0],
                dist.distribution.mean.tanh().numpy(),
            )
            u = torch.linspace(-9, 9, 26).reshape(13, 2)
            box = u.tanh()
            ref = dist.distribution.log_prob(u).sum(-1)
            jac = 2 * (np.log(2.0) - u - torch.nn.functional.softplus(-2 * u))
            _, logp, entropy = policy.evaluate_actions(
                observations, torch.cat((box, u), dim=1)
            )
            torch.testing.assert_close(logp, ref - jac.sum(-1))
            assert torch.isfinite(entropy).all() and ppo.adam_steps(model) == 0
            assert model.num_timesteps == 0


def test_ppo_paired_bootstrap():
    def rows(n, wins, interceptions):
        return [
            [
                i,
                1,
                (
                    "interception"
                    if i < interceptions
                    else ("save" if i < wins else "goal")
                ),
            ]
            for i in range(n)
        ]

    # Identical physical outcomes across seeds imply identical scenario uncertainty.
    panel = []
    for _ in range(3):
        control = {"fresh": rows(200, 40, 20), "adaptive": rows(100, 10, 0)}
        demo = {"fresh": rows(200, 40, 30), "adaptive": rows(100, 20, 0)}
        panel.append([control, demo])
    r = ppo.terminal_effects(panel, 412)
    assert r["passed"] and r["fresh"]["equal_pair"]["interception"]["estimate_pp"] == 5
    assert r["fresh"]["equal_pair"]["prevention"]["ci95_pp"] == [0.0, 0.0]
    np.testing.assert_array_equal(
        r["fresh"]["equal_pair"]["interception"]["ci95_pp"],
        r["fresh"]["pairs"][0]["interception"]["ci95_pp"],
    )
    assert r["adaptive"]["equal_pair"]["prevention"]["estimate_pp"] == 10
    for pair in panel:
        pair[1]["fresh"] = rows(200, 38, 30)
    assert not ppo.terminal_effects(panel, 412)["passed"]


def test_ppo_exclusive_and_source():
    assert ppo.digest(ppo.CONFIG) == ppo.CONFIG_SHA
    obs, actions = ppo.demos()
    assert obs.shape == (5194, 14) and actions.shape == (5194, 2)


def test_closed_six_cell_readback(tmp_path):
    """Fabricate all ledger shapes and counts, then verify a single changed checkpoint fails."""
    import json
    import pytest

    cfg = json.loads((Path(ppo.__file__).with_name("ppo_plan.json")).read_bytes())
    cfg["banks"] = dict(
        train=[100, 10000],
        diagnostic=[10000, 10064],
        fresh=[11000, 11200],
        adaptive=[12000, 12100],
    )
    for pair in cfg["pairs"]:
        for arm in ppo.ARMS:
            folder = tmp_path / str(pair["seed"]) / arm
            folder.mkdir(parents=True)
            data = dict(
                actor="same",
                critic="same",
                log_std="same",
                postfit_actor="prefit" if arm == "demo" else "same",
                supervised_updates=2000 if arm == "demo" else 0,
                supervised_row_draws=256000 if arm == "demo" else 0,
            )
            ppo.write(
                folder / "initial.json",
                dict(
                    initial="paired", rng={}, online_rng={}, fit=data, native_updates=0
                ),
            )
            stream = np.random.default_rng(pair["reset"])
            reset_ids = stream.integers(100, 10000, 257)
            (folder / "training.jsonl").write_text(
                "".join(
                    json.dumps([160 * (i + 1), int(sid), 160, "goal"]) + "\n"
                    for i, sid in enumerate(reset_ids[:-1])
                )
            )
            for step in ppo.STEPS:
                archive = folder / f"model-{step}.zip"
                archive.write_bytes(f"fixture {step}".encode())
                counts = {}
                for bank in (
                    ("diagnostic", "fresh", "adaptive")
                    if step == 40960
                    else ("diagnostic",)
                ):
                    ids = range(*cfg["banks"][bank])
                    counts[bank] = len(ids)
                    (folder / f"{step}-{bank}.jsonl").write_text(
                        "".join(json.dumps([sid, 1, "save"]) + "\n" for sid in ids)
                    )
                ppo.write(
                    folder / f"checkpoint-{step}.json",
                    dict(
                        step=step,
                        model_zip_sha256=ppo.digest(archive),
                        adam=step // 2048 * 80,
                        evaluation_steps=counts,
                    ),
                )
            ppo.write(
                folder / "cell.json",
                dict(
                    train_steps=40960,
                    eval_steps=620,
                    native_adam=1600,
                    native_epochs=200,
                    native_rows=409600,
                    train_resets=257,
                    last_train_scenario=int(reset_ids[-1]),
                    supervised_updates=data["supervised_updates"],
                    supervised_rows=data["supervised_row_draws"],
                ),
            )
    summary = ppo.reconcile(tmp_path, cfg)
    assert len(summary["curves"]) == 42 and not summary["effects"]["passed"]
    assert (
        summary["totals"]["native_adam"] == 9600
        and summary["totals"]["eval_encounters"] == 3720
    )
    archive.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checkpoint identity"):
        ppo.reconcile(tmp_path, cfg)
