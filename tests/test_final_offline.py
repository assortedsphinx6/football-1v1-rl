"""Bounded manufactured fits only. No scientific-dose or simulator calls."""

from dataclasses import asdict
from pathlib import Path
import hashlib

import numpy as np
import pytest
import torch

from football_rl import offline_learning as native
from football_rl.research import final_data as d, final_offline as f
from football_rl.research.final_contract import Artifact, Fit
from test_final_data import four_views, ManufacturedRun, input_ref


def manufactured_fit(root, refs, algorithm, *, condition="D"):
    version = d.DESIGN["conditions"][condition][0]
    pins = {key: asdict(v) for key, v in zip("ABCD", refs, strict=True)}
    rng = input_ref(
        root,
        "fit-rng.json",
        dict(
            schema="football-final-offline-rng/v1",
            blocks=[
                dict(actor_init=10 + i, critic_init=20 + i, offline_row=30 + i)
                for i in range(3)
            ],
        ),
    )
    envs = {
        k: asdict(d.reference(root, root / f"factory-{k}.json")) for k in ("v1", "v2")
    }
    # In production the driver/config refs are exact raw Git bytes. Fakes are identified explicitly here.
    driver = input_ref(root, "fixture-offline-driver.json", ["manufactured", "offline"])
    cfg = d.reference(root, root / "config.json")
    plan = input_ref(
        root,
        f"fit-plan-{algorithm}-{condition}.json",
        dict(
            views=pins,
            environments=envs,
            driver=asdict(driver),
            config=asdict(cfg),
            rng_manifest=asdict(rng),
            cell=f"{algorithm}.0.{condition}",
            runtime=asdict(d.reference(root, root / "runtime.json")),
        ),
    )
    return Fit(
        algorithm,
        0,
        condition,
        Artifact(**envs[version]),
        rng,
        Artifact(**pins[condition]),
        plan,
    )


def optimizer_equal(left, right):
    assert left.keys() == right.keys()
    assert left["param_groups"] == right["param_groups"]
    assert left["state"].keys() == right["state"].keys()
    for k, state in left["state"].items():
        for name in state:
            assert torch.equal(state[name], right["state"][k][name])


@pytest.mark.parametrize(
    "recipe,p", [("original", [0.25] * 4), ("improved", [0.5, 1 / 6, 1 / 6, 1 / 6])]
)
def test_unequal_episode_probabilities(recipe, p):
    assert np.allclose(d.probabilities(np.array([21, 4, 4, 4]), recipe), p)


@pytest.mark.parametrize("algorithm", ["bc", "iql"])
def test_bounded_public_fit_matches_direct_native_updates(
    four_views, monkeypatch, algorithm
):
    root, refs = four_views
    condition = "A" if algorithm == "bc" else "D"
    version, recipe = d.DESIGN["conditions"][condition]
    fit = manufactured_fit(root, refs, algorithm, condition=condition)
    run = ManufacturedRun(root, fit.execution_plan)
    plan = d.read_json(root, fit.execution_plan)
    assert d.DESIGN["offline_batches"] == 5000 and d.DESIGN["batch_size"] == 128
    monkeypatch.setitem(d.DESIGN, "offline_batches", 2)
    ref = f.fit_offline(fit, factory=None, run=run, output_root=str(root))
    folder = Path(ref.path).parent
    report = d.read_json(root, d.reference(root, root / folder / "fit.json"))
    end = torch.load(ref.verified_path(root), weights_only=True)
    train = d.read_view(
        fit.dataset_view, version=version, recipe=recipe, output_root=root
    )
    seed = report["seeds"]
    model = native.Learner(
        algorithm, seed["actor_init"], dict(f._config(), critic_seed_base=10)
    )
    assert report["initial"]["actor"] == native.tensor_hash(model.actor)
    rng = np.random.default_rng(seed["offline_row"])
    weights = None
    if recipe == "improved":
        unique, counts = np.unique(train["episode"], return_counts=True)
        mass = {k: 1 / (len(unique) * n) for k, n in zip(unique, counts)}
        weights = np.array([mass[k] for k in train["episode"]])
    for i in range(2):
        idx = rng.choice(len(train["episode"]), 128, p=weights)
        assert (
            hashlib.sha256(idx.astype("<i8").tobytes()).hexdigest()
            == report["batch_indices_sha256"][i]
        )
        model.update(
            {
                k: torch.from_numpy(train[k][idx])
                for k in ("obs", "action", "next_obs", "terminated", "reward")
            }
        )
    assert report["model_sha256"] == native.tensor_hash(model)
    for key, opt in model.optimizers.items():
        optimizer_equal(opt.state_dict(), end["optimizers"][key])
    assert report["adam"] == model.counters() and report["environment_calls"] == 0
    receipt = d.read_json(root, d.reference(root, root / folder / "receipt.json"))
    assert receipt["counts"] == run.per_cell[plan["cell"]]
    assert (
        receipt["counts"]["actor_updates"] == 2
        and receipt["counts"]["offline_rows"] == 256
    )
    assert (
        receipt["counts"]["attempted_resets"] == receipt["counts"]["train_steps"] == 0
    )
    with f.custody(root):
        act = f.load_offline(ref, algorithm=algorithm, device="cpu")
        for x in f.PROBE:
            with torch.no_grad():
                np.testing.assert_array_equal(
                    act(x), model.actor(torch.from_numpy(x)).numpy()
                )


def test_custody_tamper_and_historical_layouts(tmp_path, monkeypatch):
    model = native.Learner("bc", 9, f._config()).eval()
    for name, metadata in (
        (
            "m4",
            dict(
                method="bc",
                seed=9,
                kind="official",
                config_sha256=f.CONFIG_SHA,
                manifest_sha256="3" * 64,
            ),
        ),
        ("r5", {}),
    ):
        path = tmp_path / (name + ".pt")
        torch.save(
            dict(
                metadata,
                state=model.state_dict(),
                optimizers={"actor": model.optimizers["actor"].state_dict()},
            ),
            path,
        )
        ref = d.reference(tmp_path, path)
        with pytest.raises(ValueError, match="custody"):
            f.load_offline(ref, algorithm="bc", device="cpu")
        with f.custody(tmp_path):
            act = f.load_offline(ref, algorithm="bc", device="cpu")
            assert np.array_equal(
                np.stack([act(x) for x in f.PROBE]), f._actions(model.actor, "cpu")
            )
            with pytest.raises((RuntimeError, ValueError)):
                f.load_offline(ref, algorithm="iql", device="cpu")
    with f.custody(tmp_path):

        def deserialization_forbidden(*args, **kw):
            pytest.fail("Deserialized unverified bytes")

        monkeypatch.setattr(torch, "load", deserialization_forbidden)
        path.write_bytes(b"tampered")
        with pytest.raises(ValueError, match="Custody digest"):
            f.load_offline(ref, algorithm="bc", device="cpu")
        link = tmp_path / "escape"
        link.symlink_to(tmp_path.parent)
        with pytest.raises(ValueError, match="outside root"):
            f.load_offline(
                Artifact("escape/absent.pt", "3" * 64), algorithm="bc", device="cpu"
            )


def test_fit_refuses_factory_or_missing_other_version(four_views):
    root, refs = four_views
    fit = manufactured_fit(root, refs, "bc", condition="B")
    with pytest.raises(ValueError, match="factory"):
        f.fit_offline(
            fit,
            factory=lambda: pytest.fail("invoked factory"),
            run=None,
            output_root=root,
        )
    plan = d.read_json(root, fit.execution_plan)
    del plan["views"]["D"]
    with pytest.raises(ValueError, match="Expected fields"):
        f._training_view(fit, root, plan)
    with pytest.raises(RuntimeError, match="Environment call"), f._without_env():
        f.gym.make("Football1v1-v0")


def test_guard_catches_swallowed_environment_attempt():
    with pytest.raises(ValueError, match="Suppressed"):
        with f._without_env():
            with pytest.raises(RuntimeError):
                f.Scenario.from_id(0, None)
