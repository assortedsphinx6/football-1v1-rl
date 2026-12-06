"""Manufactured tensors and fake replay transitions. All env entry points raise."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runner import PRIOR, ARMS, retention_monitor, intervals

sys.path.insert(0, str(PRIOR / "results/r2"))
import experiment as prior
from test_native import make, fill, equal_state
from loss import Imitation
import torch
import numpy as np


def tensors():
    x = torch.arange(1400, dtype=torch.float32).reshape(100, 14) / 1400
    return x, torch.stack((x[:, 1], -x[:, 7]), dim=1)


def test_sum_of_gradients_and_independent_stream():
    test, ref = make(), make()
    x, y = tensors()
    sampler = np.random.default_rng(87)
    treatment = Imitation(test.actor, x, y, 87)
    torch.manual_seed(44)
    native_obs = torch.randn(7, 14)
    native_labels = torch.randn(7, 2)
    # Independently combine both losses in one graph and one backward pass.
    for i in range(3):
        for actor in [test.actor, ref.actor]:
            actor.optimizer.zero_grad()
            mu, *_ = actor.get_action_dist_params(native_obs)
            primary = (mu.tanh() - native_labels).square().mean()
            if actor is ref.actor:
                ix = sampler.integers(len(x), size=128)
                u, *_ = actor.get_action_dist_params(x[ix])
                primary = primary + 0.10 * (u.tanh() - y[ix]).square().mean()
            primary.backward()
            before = torch.get_rng_state()
            npstate = np.random.get_state()
            actor.optimizer.step()
            assert torch.equal(before, torch.get_rng_state())
            newstate = np.random.get_state()
            np.testing.assert_equal(npstate, newstate)
        for a, b in zip(test.actor.parameters(), ref.actor.parameters()):
            torch.testing.assert_close(a, b, atol=2e-7, rtol=1e-6)
    assert treatment.report()["row_draws"] == 384
    # Scale-head has no direct imitation gradient.
    assert test.actor.log_std.weight.grad is None


def test_native_sac_control_and_first_joint_step():
    x, y = tensors()
    baseline = make()
    fill(baseline)
    torch.manual_seed(108)
    np.random.seed(109)
    baseline.train(1, 8)
    torch_draw = torch.rand(6)
    numpy_draw = np.random.random(6)
    for arm in ARMS:
        model = make()
        with retention_monitor(prior, arm, (x, y), 87):
            monitor = prior.attach(model, False)
            fill(model)
            torch.manual_seed(108)
            np.random.seed(109)
            model.train(1, 8)
            report = monitor.report()
            assert torch.equal(torch_draw, torch.rand(6))
            np.testing.assert_equal(numpy_draw, np.random.random(6))
            equal_state(model.critic.state_dict(), baseline.critic.state_dict())
            equal_state(
                model.critic_target.state_dict(), baseline.critic_target.state_dict()
            )
            equal_state(model.log_ent_coef, baseline.log_ent_coef)
            assert report["optimizer_steps"] == dict(actor=1, critic=1, alpha=1)
            assert report["auxiliary"]["row_draws"] == (
                128 if arm == "auxiliary" else 0
            )
            assert report["replay_row_draws"] == 8
            same = all(
                torch.equal(a, b)
                for a, b in zip(model.actor.parameters(), baseline.actor.parameters())
            )
            assert same == (arm == "ordinary")
            if same:
                equal_state(
                    model.actor.optimizer.state_dict(),
                    baseline.actor.optimizer.state_dict(),
                )
        assert prior.ARMS == ("ordinary", "freeze")


def test_conditional_intervals():
    import json

    x = np.zeros((3, 200, 3))
    x[0, :, :] = 1
    out = intervals(x, 17, True)
    assert out[0]["interception"]["effect_pp"] == 100
    np.testing.assert_allclose(out[-1]["interception"]["ci95"], [100 / 3] * 2)
    json.dumps(out, allow_nan=False)


def test_final_checkpoint_roundtrip(tmp_path):
    from runner import read, save_endpoint, sha

    model = make()
    fill(model)
    model.train(1, 8)
    save_endpoint(model, tmp_path)
    assert sha(tmp_path / "final.pt") == read(tmp_path / "final_hash.json")["sha256"]
    ck = torch.load(tmp_path / "final.pt", weights_only=True)
    equal_state(ck["policy"], model.policy.state_dict())
    equal_state(ck["actor_adam"], model.actor.optimizer.state_dict())
    equal_state(ck["alpha_adam"], model.ent_coef_optimizer.state_dict())
    assert ck["native_updates"] == 1


def test_whole_receipt_serializes(tmp_path):
    import json
    import runner

    # Fabricated completed ledgers; exercise real score, paired readback and JSON writing.
    reg = {
        "pairs": [{"seed": i} for i in range(3)],
        "banks": {k: [0, 4] for k in ("diagnostic", "fresh", "adaptive")},
        "bootstrap_seed": 38,
        "max_eval_steps": 1000,
        "exact_totals": {"online_steps": 614400, "eval_encounters": 168},
    }
    for pair in reg["pairs"]:
        for arm in ARMS:
            f = tmp_path / str(pair["seed"]) / arm
            f.mkdir(parents=True)
            (f / "final.pt").write_bytes(b"fixture")
            runner.save(f / "final_hash.json", dict(sha256=runner.sha(f / "final.pt")))
            for w in ("initial", "prefit", "warmup", "initial_diagnostics"):
                runner.save(f / (w + ".json"), {"fixture": True})
            ledgers = {}
            for t in runner.STEPS:
                (f / f"actor-{t}.pt").write_bytes(b"actor")
                n = max(t - 512, 0)
                counts = dict.fromkeys(("actor", "alpha", "critic"), n)
                nb = n if arm == "auxiliary" else 0
                mon = dict(
                    optimizer_steps=counts,
                    replay_transitions=t,
                    replay_row_draws=64 * n,
                    auxiliary=dict(row_draws=nb * 128, batches=nb),
                )
                runner.save(
                    f / f"checkpoint-{t}.json",
                    dict(
                        monitor=mon,
                        updates=counts,
                        actor_sha=runner.sha(f / f"actor-{t}.pt"),
                    ),
                )
                for bank in (
                    ("diagnostic", "fresh", "adaptive")
                    if t == 102400
                    else ("diagnostic",)
                ):
                    rows = [
                        [
                            sid,
                            2,
                            (
                                "interception"
                                if arm == "auxiliary" and bank != "diagnostic"
                                else "goal"
                            ),
                        ]
                        for sid in range(4)
                    ]
                    (f / f"{t}-{bank}.jsonl").write_text(
                        "".join(json.dumps(row + [0.1, 0, 0]) + "\n" for row in rows)
                    )
                    ledgers[bank, t] = rows
            runner.save(
                f / "report.json",
                dict(
                    **prior.cell_report(ledgers, reg["banks"]),
                    supervision=dict(updates=2000, rows_drawn=256000),
                ),
            )
    answer = runner.reconcile(tmp_path, reg, prior)
    runner.save(tmp_path / "fixture-complete.json", answer)
    assert answer["passes"] is True
    assert answer["totals"]["aux_draws"] == 39124992
    assert (
        answer["conditional_intervals"]["fresh"][-1]["interception"]["effect_pp"] == 100
    )
