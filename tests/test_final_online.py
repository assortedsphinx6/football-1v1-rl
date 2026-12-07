"""Manufactured observations, demonstrations, transitions and native update comparisons.

Run from the checkout with PYTHONPATH=src and the pinned Python 3.11 runtime.
The parity tests use Git blobs from the two sealed prefit sources and the R3,
R5 and R7 commits below. Fetch their research refs before testing a shallow
clone. F1B_R2_HISTORICAL_ROOT optionally points to the M3 official-01 custody
directory. Those six archived actors see fixed public vectors only.
"""

import ast
from contextlib import nullcontext
from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import time

import gymnasium as gym
import numpy as np
import pytest
import torch

from football_rl.research import final_online as online
from football_rl.research.final_contract import Artifact, Fit
from football_rl.research.protocol import canonical, digest
from football_rl.official import learner_state, rng_state
from football_rl.ppo_actions import TransformedPPO, TransformedPolicy
from stable_baselines3 import SAC

SEEDS = dict(
    actor_init=131,
    critic_init=213,
    policy_action=317,
    online_sampling=439,
    prefit_row=523,
    reset_order=631,
)
R3 = "9ab565f92ad4a62b64ca6f46d95afd2fd357b9e8"
R5 = "f1d3fd0c15a2768596f23822e0b9d7016f1a707d"
R7 = "809374f6d0db49196d1f760b5b2b63a6675a7586"
LATENT = dict(
    start_x=7.0,
    start_y=0.0,
    dribble_speed=5.0,
    shot_speed=19.0,
    release_distance=9.0,
    target_y=0.0,
)
torch.set_num_threads(1)


class Frames(gym.Env):
    """Deterministic short public sequences with both true and time-limit endings."""

    def __init__(self, assignment=None):
        cfg = online.config()
        self.observation_space = gym.spaces.Box(
            np.array(cfg["observation"]["low"], np.float32),
            np.array(cfg["observation"]["high"], np.float32),
        )
        self.action_space = gym.spaces.Box(-1, 1, (2,), np.float32)
        self.assignment = assignment
        self.episode = -1
        self.actions = []

    def observation(self):
        x = np.full(14, 0.3, np.float32)
        x[0], x[-1] = (self.episode % 7) / 7, self.t / 160
        return x

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.episode += 1
        self.t = 0
        info = {}
        if self.assignment:
            a = self.assignment()
            latent = LATENT
            info = dict(
                final_reset=dict(
                    episode=asdict(a),
                    scenario=latent,
                    scenario_sha256=digest(canonical(latent)),
                    shot_key=a.key("episode_shot"),
                    policy_key=a.key("policy_action"),
                )
            )
        return self.observation(), info

    def step(self, action):
        self.t += 1
        self.actions.append(action.copy())
        end = self.t == 9
        trunc = end and self.episode % 2 == 0
        reward = float(end and not trunc)
        return (
            self.observation(),
            reward,
            end and not trunc,
            trunc,
            {"outcome": "truncated" if trunc else "save"},
        )


def no_debit(**counts):
    return nullcontext()


def ref(root, name, value):
    p = root / name
    p.write_bytes(canonical(value))
    return Artifact(name, online.file_digest(p))


@lru_cache
def source(commit, path):
    return subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=online.ROOT)


def native_prefit(algorithm):
    # Execute the precise registered function body on manufactured minibatches
    # without importing the old scientific driver or touching historical allocations.
    ppo = algorithm == "ppo"
    filename = (
        "results/r2_wave2/ppo.py"
        if ppo
        else "results/m3_failure_modes/demo_init_sac/run.py"
    )
    tree = ast.parse(source(online.PREFIT_SOURCE[algorithm], filename))
    names = {"prefit", "require", "tensor_hash"} if ppo else {"fit"}
    tree.body = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    import hashlib

    ns = dict(np=np, torch=torch, hashlib=hashlib, time=time, require=online.require)
    exec(compile(tree, filename, "exec"), ns)
    return ns["prefit" if ppo else "fit"]


@pytest.mark.parametrize("algorithm", ["ppo", "sac"])
def test_prefit_native_reference_and_parameter_ownership(algorithm):
    rng = np.random.default_rng(18)
    rows = dict(
        obs=rng.uniform(0, 1, (149, 14)).astype("f4"),
        action=rng.uniform(-1, 1, (149, 2)).astype("f4"),
    )
    a = online._construct(algorithm, Frames(), SEEDS, "cpu")
    b = online._construct(algorithm, Frames(), SEEDS, "cpu")
    assert learner_state(a) == learner_state(b)
    changed_critic = online._construct(
        algorithm, Frames(), dict(SEEDS, critic_init=1001), "cpu"
    )
    assert (
        online._witness(changed_critic)["actor_mean"]
        == online._witness(a)["actor_mean"]
    )
    assert online._witness(changed_critic)["critic"] != online._witness(a)["critic"]
    native_prefit(algorithm)(
        b.policy if algorithm == "ppo" else b.actor,
        torch.tensor(rows["obs"]),
        torch.tensor(rows["action"]),
        SEEDS["prefit_row"],
        2000,
    )
    witness = online._prefit(a, algorithm, rows, SEEDS["prefit_row"], no_debit)
    assert learner_state(a) == learner_state(b)
    before, after = witness["before"], witness["after"]
    changed = {
        n for n in before["tensors"] if before["tensors"][n] != after["tensors"][n]
    }
    assert changed == set(witness["trainable"])
    assert before["native_rng_states"] == after["native_rng_states"]
    assert (before["scale_outputs"] == after["scale_outputs"]) == (algorithm == "ppo")
    idx = np.random.default_rng(SEEDS["prefit_row"]).integers(149, size=(2000, 128))
    assert witness["rows_sha256"] == digest(idx.astype("<i8").tobytes())
    assert (after["supervised_updates"], after["supervised_rows"]) == (2000, 256000)


def test_native_ppo_rollout_likelihood_kl_and_update():
    env1, env2 = Frames(), Frames()
    model = online._construct("ppo", env1, SEEDS, "cpu")
    direct = TransformedPPO(
        TransformedPolicy,
        env2,
        device="cpu",
        seed=SEEDS["actor_init"],
        **online.config()["ppo"],
    )
    direct.policy.load_state_dict(model.policy.state_dict())
    w = online._NativeWork(model, SEEDS, no_debit)
    w.learn(2048)
    np.random.seed(SEEDS["online_sampling"])
    torch.manual_seed(SEEDS["policy_action"])
    direct.learn(2048, reset_num_timesteps=False)
    for k in ("actions", "log_probs", "latents", "advantages", "returns"):
        np.testing.assert_array_equal(
            getattr(model.rollout_buffer, k), getattr(direct.rollout_buffer, k)
        )
    np.testing.assert_array_equal(env1.actions, env2.actions)
    assert learner_state(model) == learner_state(direct)
    assert online._witness(model) == online._witness(direct)
    assert (
        0
        < online._clock(model.policy.optimizer)
        == online._clock(direct.policy.optimizer)
        <= 80
    )


def test_native_sac_replay_targets_and_all_optimizers():
    env1, env2 = Frames(), Frames()
    model = online._construct("sac", env1, SEEDS, "cpu")
    direct = SAC(
        "MlpPolicy",
        env2,
        device="cpu",
        seed=SEEDS["actor_init"],
        **online.config()["sac"],
    )
    direct.policy.load_state_dict(model.policy.state_dict())
    direct.action_space.seed(SEEDS["policy_action"])
    w = online._NativeWork(model, SEEDS, no_debit)
    w.learn(512)
    assert model.replay_buffer.pos == 512 and not model.actor.optimizer.state
    warm = online._replay(model)
    w.learn(1)
    # Direct SB3 collects identically from the paired policy-action stream. For
    # the single native gradient step, align the independently seeded update draws.
    direct.set_logger(model.logger)
    torch.manual_seed(SEEDS["policy_action"])
    np.random.seed(SEEDS["online_sampling"])
    direct.learn(512, reset_num_timesteps=False)
    assert online._replay(direct) == warm
    original = direct.train

    def reference_update(*args, **kwargs):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(SEEDS["online_sampling"])
            return original(*args, **kwargs)

    direct.train = reference_update
    direct.learn(1, reset_num_timesteps=False)
    np.testing.assert_array_equal(env1.actions, env2.actions)
    assert online._replay(model) == online._replay(direct)
    assert online._witness(model) == online._witness(direct)
    assert w.replay_rows == 64 and {
        online._clock(o) for o in online._optimizers(model).values()
    } == {1}
    assert learner_state(model) == learner_state(direct)


def load_pinned_module(commit, path, name, monkeypatch):
    """Use published companion source without modifying its owner's checkout."""
    import sys
    from types import ModuleType

    module = ModuleType(name)
    module.__file__ = str(online.ROOT / path)
    monkeypatch.setitem(sys.modules, name, module)
    exec(compile(source(commit, path), module.__file__, "exec"), module.__dict__)
    return module


def test_r3_native_wrapper_with_manufactured_scenarios(tmp_path, monkeypatch):
    import football_rl.research as package

    env = load_pinned_module(
        R3,
        "src/football_rl/research/final_env.py",
        "football_rl.research.final_env",
        monkeypatch,
    )
    monkeypatch.setattr(package, "final_env", env, raising=False)
    tests = load_pinned_module(
        R3, "tests/test_final_env.py", "r3_final_fixtures", monkeypatch
    )
    tests.manufactured.__wrapped__(monkeypatch)
    join = load_pinned_module(
        R7,
        "src/football_rl/research/final_join.py",
        "football_rl.research.final_join",
        monkeypatch,
    )
    for version, labels in (
        ("v1", ("direct", "dribbling")),
        ("v2", ("fixed_actual", "pressure_actual")),
    ):
        limits = dict(attempted_resets=2, completed_episodes=1, train_steps=2)
        run = join.fixture_run(tmp_path / version, "wrapper", limits)
        episodes = [tests.episode(label, 37, i) for i, label in enumerate(labels)]
        bound = join.counted_factory(
            run,
            "wrapper",
            factory=env.make_env,
            version=version,
            assignments=episodes,
            phase="train",
        )
        tests.check_training_vec_env(online.training_vec_env, version, bound)
        assert run.per_cell["wrapper"] == limits


def joined_fixture(root, algorithm, condition, monkeypatch, *, pilot=False):
    from shutil import copyfile
    from football_rl.research.final_contract import training_assignments

    join = load_pinned_module(
        R7,
        "src/football_rl/research/final_join.py",
        "football_rl.research.final_join",
        monkeypatch,
    )
    design = json.loads(
        (online.ROOT / "configs/final_integration_v1.json").read_bytes()
    )
    cell = f"{algorithm}.0.{condition}"
    version = online._version(condition)
    env = ref(root, "environment", dict(version=version, manufactured=True))
    rng = ref(
        root,
        "rng",
        dict(
            schema="football-final-online-rng/v1",
            algorithm=algorithm,
            block=0,
            seeds=SEEDS,
            shot_domain=digest(b"shot"),
            policy_domain=digest(b"policy"),
        ),
    )
    labels = (
        ("direct", "dribbling")
        if version == "v1"
        else ("fixed_actual", "pressure_actual")
    )
    rows = [[i, labels[i % 2]] for i in range(242)]
    schedule = ref(root, "schedule", rows)
    view = None
    if pilot:
        from football_rl.research import final_data

        view = ref(
            root,
            "synthetic-compact-view.json",
            dict(source_version="v1", split="train"),
        )

        # R5 owns the compact reader. This fixture uses manufactured public rows only.
        def manufactured_rows(given, *, version, output_root):
            assert given == view and version == online._version(condition)
            assert online._json(given, Path(output_root))["split"] == "train"
            gen = np.random.default_rng(227)
            return dict(
                obs=gen.random((137, 14), dtype=np.float32),
                action=gen.uniform(-1, 1, (137, 2)).astype("f4"),
            )

        monkeypatch.setattr(
            final_data, "pilot_prefit_rows", manufactured_rows, raising=False
        )
    elif condition in ("B", "D"):
        import football_rl.research as package

        data = load_pinned_module(
            R5,
            "src/football_rl/research/final_data.py",
            "football_rl.research.final_data",
            monkeypatch,
        )
        monkeypatch.setattr(package, "final_data", data, raising=False)
        module = load_pinned_module(
            R5, "tests/test_final_data.py", "r5_manufactured_views", monkeypatch
        )
        original, view = module.manufactured_views(root, version)
        with pytest.raises(ValueError):
            online._rows(original, version, root)
        with pytest.raises(ValueError):
            online._rows(view, "v1" if version == "v2" else "v2", root)
        train = online._rows(view, version, root)
        manifest = data.read_json(root, view)
        union = data.read_json(root, Artifact(**manifest["collection"]))
        assert all(
            union["episodes"][int(i)]["split"] == "train"
            for i in np.unique(train["episode"])
        )
    else:
        monkeypatch.setattr(
            online,
            "_rows",
            lambda *args: pytest.fail("Native control opened a dataset"),
        )
    cfg = online._reference(root, Path(copyfile(online.CONFIG, root / "config")))
    driver = online._reference(root, Path(copyfile(online.__file__, root / "driver")))
    plan = ref(
        root,
        "plan",
        dict(
            schema="football-final-online-plan/v1",
            cell=cell,
            version=version,
            device="cpu",
            environment_sha256=env.sha256,
            rng_sha256=rng.sha256,
            view_sha256=view.sha256 if view else None,
            schedule=asdict(schedule),
            config=asdict(cfg),
            driver=asdict(driver),
            **(
                dict(
                    scope="f1-pilot",
                    checkpoints=[0, 2048],
                    train_steps=2048,
                    prefit_batches=8,
                )
                if pilot
                else {}
            ),
        ),
    )
    limits = dict.fromkeys(design["receipt_schema"]["counts"], 1000000)
    if pilot:
        limits.update(train_steps=2048, supervised_updates=8, supervised_rows=1024)
    doses = online.PILOT_CHECKPOINTS if pilot else online.CHECKPOINTS
    source_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=online.ROOT, text=True
    ).strip()
    inputs = dict(
        environment=env,
        rng_manifest=rng,
        plan=plan,
        schedule=schedule,
        config=cfg,
        driver=driver,
    )
    if view:
        inputs["dataset_view"] = view
    domains = dict(episode_shot=digest(b"shot"), policy_action=digest(b"policy"))
    host_cell = dict(
        format="r7-native",
        stage="training",
        version=version,
        algorithm=algorithm,
        block=0,
        condition=condition,
        snapshots=list(doses),
        inputs={k: asdict(v) for k, v in inputs.items()},
        domains=domains,
        schedule=[
            dict(
                occurrence=i,
                stratum=i % 2,
                physical_id=idx,
                opponent=name,
                latent_sha256=digest(canonical(LATENT)),
            )
            for i, (idx, name) in enumerate(rows)
        ],
        limits=limits,
        exact=dict(train_steps=doses[-1]),
        required_outputs=["usage"],
        resource_limits=dict(wall_seconds=900, output_bytes=2**30),
    )
    runtime = ref(
        root,
        "online-runtime.json",
        dict(scope="manufactured", torch=torch.__version__, numpy=np.__version__),
    )
    registration = ref(
        root,
        "online-registration.json",
        dict(
            schema="football-f1-host-registration/v1",
            status="registered",
            scope="manufactured",
            allocation="synthetic-online",
            source_commit=source_commit,
            host_id="fixture",
            runtime_sha256=runtime.sha256,
            physical_ids={"training": [0, 242]},
            namespace={"training": [0, 242]},
            cells={cell: host_cell},
        ),
    )
    release = ref(
        root,
        "online-release.json",
        dict(scope="manufactured", registration_sha256=registration.sha256),
    )
    run = join.fixture_run(
        root / "claim",
        cell,
        limits,
        inputs={plan.path: plan.sha256},
        source_commit=source_commit,
        final_context=dict(
            registration_sha256=registration.sha256,
            release_sha256=release.sha256,
            runtime_sha256=runtime.sha256,
            host_id="fixture",
            claim_id="fixture-claim",
        ),
    )
    if pilot:
        run._spec["scope"] = "f1-pilot"
        run._spec["cells"][cell] = host_cell
    assignments = training_assignments(
        version, rows, shot_domain=digest(b"shot"), policy_domain=digest(b"policy")
    )
    counted = join.counted_factory(
        run,
        cell,
        factory=lambda version, *, assignment: Frames(assignment),
        version=version,
        assignments=assignments,
        phase="train",
    )
    return Fit(algorithm, 0, condition, env, rng, view, plan), counted, run


@pytest.mark.parametrize("algorithm,condition", [("sac", "D"), ("ppo", "A")])
def test_public_fit_loader_and_checkpoint_census(
    tmp_path, monkeypatch, algorithm, condition
):
    design = json.loads(
        (online.ROOT / "configs/final_integration_v1.json").read_bytes()
    )
    assert (
        list(online.CHECKPOINTS) == design["online_diagnostics"]
        and online.CHECKPOINTS[-1] == 102400
    )
    doses = (0, 513, 514, 515, 516) if algorithm == "sac" else (0, 2048)
    monkeypatch.setattr(online, "CHECKPOINTS", doses)
    fit, factory, run = joined_fixture(tmp_path, algorithm, condition, monkeypatch)
    endpoint = online.fit_online(
        fit, factory=factory, run=run, output_root=str(tmp_path)
    )
    folder = endpoint.verified_path(tmp_path).parent
    receipt = json.loads((folder / "receipt.json").read_bytes())
    assert receipt["status"] == "completed" and receipt["failure"] is None
    readback = online.read_online_fit(
        online._reference(tmp_path, folder / "receipt.json"),
        output_root=str(tmp_path),
        manufactured=True,
    )
    assert readback["endpoint"] == asdict(endpoint) and sorted(
        readback["checkpoints"]
    ) == list(doses)
    counts = receipt["counts"]
    assert (
        counts["attempted_resets"] == doses[-1] // 9 + 1
        and counts["completed_episodes"] == doses[-1] // 9
    )
    assert counts["open_training_episodes"] == 1 and counts["train_steps"] == doses[-1]
    assert counts["supervised_rows"] == (256000 if condition == "D" else 0)
    if algorithm == "sac":
        assert (
            counts["actor_updates"]
            == counts["temperature_updates"]
            == counts["joint_critic_updates"]
            == 4
        )
        assert counts["replay_rows"] == 256
        assert torch.load(folder / "prefit-adam.pt", weights_only=True)["state"]
        assert (folder / "warmup.json").is_file()
    else:
        assert 0 < counts["ppo_joint_updates"] <= 80
    obs = np.linspace(0, 1, 14, dtype=np.float32)
    with online.online_custody(tmp_path, manufactured=True):
        for dose in doses:
            ck = json.loads((folder / f"checkpoint-{dose}.json").read_bytes())
            model = online._load(Artifact(**ck["actor"]), algorithm, "cpu")
            policy = online.load_online(
                Artifact(**ck["actor"]), algorithm=algorithm, device="cpu"
            )
            np.testing.assert_array_equal(
                policy(obs), model.predict(obs, deterministic=True)[0]
            )
            assert ck["train_steps"] == model.num_timesteps == dose
            assert ck["unfinished_steps"] == dose % 9
        with pytest.raises(ValueError):
            policy(obs[:12])
        with pytest.raises(ValueError):
            online.load_online(
                endpoint, algorithm="sac" if algorithm == "ppo" else "ppo", device="cpu"
            )
        bad = Artifact(endpoint.path, digest(b"substitution"))
        with pytest.raises(ValueError, match="custody"):
            online.load_online(bad, algorithm=algorithm, device="cpu")
    with pytest.raises(ValueError, match="custody"):
        online.load_online(endpoint, algorithm=algorithm, device="cpu")
    with pytest.raises(ValueError):
        online.fit_online(fit, factory=factory, run=run, output_root=str(tmp_path))


def test_failures_preserve_partial_receipt_and_unfinished_work(tmp_path, monkeypatch):
    fit, factory, run = joined_fixture(tmp_path, "sac", "A", monkeypatch)
    run._spec["cells"]["sac.0.A"]["limits"]["train_steps"] = 11
    with pytest.raises(ValueError, match="budget"):
        online.fit_online(fit, factory=factory, run=run, output_root=str(tmp_path))
    f = run.outputs / "sac.0.A"
    r = json.loads((f / "receipt.json").read_bytes())
    assert (
        online.read_online_fit(
            online._reference(tmp_path, f / "receipt.json"),
            output_root=str(tmp_path),
            manufactured=True,
        )["status"]
        == "failed"
    )
    assert r["status"] == "failed" and r["counts"]["train_steps"] == 11
    assert (
        r["counts"]["attempted_resets"] == 2
        and r["counts"]["open_training_episodes"] == 1
    )
    assert (f / "checkpoint-0.json").is_file() and not (f / "actor-102400.zip").exists()


@pytest.mark.parametrize("algorithm", ["ppo", "sac"])
def test_historical_zip_format_and_public_action_parity(
    tmp_path, algorithm, monkeypatch
):
    # Manufacture the prior SB3 envelope. Frozen M3 archive checks are exercised
    # separately when private custody is available; this test never trains the model.
    m = online._construct(algorithm, Frames(), SEEDS, "cpu")
    m.num_timesteps = 204800
    path = tmp_path / "opaque-archive"
    with path.open("xb") as f:
        m.save(f)
    actor = online._reference(tmp_path, path)
    monkeypatch.setattr(
        online, "_historical", lambda: {actor.sha256: (algorithm, m.seed)}
    )
    with online.online_custody(tmp_path):
        before = rng_state(m)
        policy = online.load_online(actor, algorithm=algorithm, device="cpu")
        for x in online._probe(m).cpu().numpy():
            np.testing.assert_array_equal(
                m.predict(x, deterministic=True)[0], policy(x)
            )
        assert rng_state(m) == before
    with pytest.raises(ValueError, match="absolute"):
        with online.online_custody("."):
            pass


def test_loader_rejects_relabelled_archive_before_policy_use(tmp_path, monkeypatch):
    from zipfile import ZipFile

    fit, factory, run = joined_fixture(tmp_path, "sac", "A", monkeypatch)
    monkeypatch.setattr(online, "CHECKPOINTS", (0,))
    endpoint = online.fit_online(
        fit, factory=factory, run=run, output_root=str(tmp_path)
    )
    with online.online_custody(tmp_path):
        with pytest.raises(ValueError, match="Misidentified"):
            online.load_online(endpoint, algorithm="sac", device="cpu")
    forged = tmp_path / "relabelled"
    with ZipFile(endpoint.verified_path(tmp_path)) as z, ZipFile(forged, "w") as other:
        for name in z.namelist():
            body = z.read(name)
            if name == "data":
                data = json.loads(body)
                data["final_online_identity"]["condition"] = "D"
                body = json.dumps(data).encode()
            other.writestr(name, body)
    with online.online_custody(tmp_path, manufactured=True):
        with pytest.raises(ValueError, match="Misidentified"):
            online.load_online(
                online._reference(tmp_path, forged), algorithm="sac", device="cpu"
            )


def test_native_plan_binding_and_unshared_rng_roles(tmp_path, monkeypatch):
    from dataclasses import replace

    fit, factory, run = joined_fixture(tmp_path, "sac", "A", monkeypatch)
    incorrect = ref(tmp_path, "unknown", {"cell": "sac.0.A"})
    with pytest.raises(ValueError, match="Unregistered"):
        online.fit_online(
            replace(fit, execution_plan=incorrect),
            factory=factory,
            run=run,
            output_root=str(tmp_path),
        )
    rng = online._json(fit.rng_manifest, tmp_path)
    rng["seeds"]["prefit_row"] = rng["seeds"]["online_sampling"]
    wrong_rng = ref(tmp_path, "alias", rng)
    plan = online._json(fit.execution_plan, tmp_path)
    plan["rng_sha256"] = wrong_rng.sha256
    wrong_plan = ref(tmp_path, "registered-alias", plan)
    run._spec["inputs"][wrong_plan.path] = wrong_plan.sha256
    with pytest.raises(ValueError, match="RNG seeds"):
        online.fit_online(
            replace(fit, rng_manifest=wrong_rng, execution_plan=wrong_plan),
            factory=factory,
            run=run,
            output_root=str(tmp_path),
        )
    assert not (run.outputs / "sac.0.A").exists()


def test_ppo_kl_rejection_only_debits_executed_adam(monkeypatch):
    from collections import Counter
    from contextlib import contextmanager

    model = online._construct("ppo", Frames(), SEEDS, "cpu")
    samples = model.rollout_buffer._get_samples
    calls = 0

    def mismatched_old_likelihood(*args, **kwargs):
        nonlocal calls
        sample = samples(*args, **kwargs)
        calls += 1
        return (
            sample
            if calls == 1
            else sample._replace(old_log_prob=sample.old_log_prob + 10.0)
        )

    monkeypatch.setattr(model.rollout_buffer, "_get_samples", mismatched_old_likelihood)
    counts = Counter()

    @contextmanager
    def debit(**work):
        yield
        counts.update(work)

    online._NativeWork(model, SEEDS, debit).learn(2048)
    assert (
        calls == 2
        and counts["ppo_joint_updates"] == online._clock(model.policy.optimizer) == 1
    )


def test_failed_automatic_reset_is_an_attempt_and_has_no_open_tail(
    tmp_path, monkeypatch
):
    fit, factory, run = joined_fixture(tmp_path, "sac", "A", monkeypatch)
    reset = Frames.reset

    def fail_second(self, **kwargs):
        if self.episode == 0:
            raise RuntimeError("manufactured interrupted reset")
        return reset(self, **kwargs)

    monkeypatch.setattr(Frames, "reset", fail_second)
    with pytest.raises(RuntimeError, match="interrupted reset"):
        online.fit_online(fit, factory=factory, run=run, output_root=str(tmp_path))
    receipt = online._reference(tmp_path, run.outputs / "sac.0.A/receipt.json")
    report = online.read_online_fit(
        receipt, output_root=str(tmp_path), manufactured=True
    )
    assert report["pending"] == {"attempted_resets": 1}
    assert {
        k: report["counts"][k]
        for k in (
            "train_steps",
            "attempted_resets",
            "completed_episodes",
            "open_training_episodes",
        )
    } == {
        "train_steps": 9,
        "attempted_resets": 2,
        "completed_episodes": 1,
        "open_training_episodes": 0,
    }


def test_archived_m3_public_actions_if_custody_is_available():
    import os

    supplied = os.environ.get("F1B_R2_HISTORICAL_ROOT")
    if not supplied:
        pytest.skip(
            "Set F1B_R2_HISTORICAL_ROOT to the M3 official-01 custody directory"
        )
    root = Path(supplied).resolve(strict=True)
    validated = set()
    with online.online_custody(root):
        for path in sorted(root.glob("*/*.zip")):
            ref = online._reference(root, path)
            algo, seed = online._historical()[ref.sha256]
            policy = online.load_online(ref, algorithm=algo, device="cpu")
            with online._preserve_rng():
                native = online.MODELS[algo].load(path, device="cpu")
            for x in online._probe(native).cpu().numpy():
                np.testing.assert_array_equal(
                    policy(x), native.predict(x, deterministic=True)[0]
                )
            validated.add((algo, seed))
    assert validated == {(algo, seed) for algo in ("ppo", "sac") for seed in range(3)}


@pytest.mark.parametrize("algorithm,condition", [("ppo", "B"), ("sac", "D")])
def test_registered_pilot_native_dose(tmp_path, monkeypatch, algorithm, condition):
    fit, factory, run = joined_fixture(
        tmp_path, algorithm, condition, monkeypatch, pilot=True
    )
    endpoint = online.fit_online(
        fit, factory=factory, run=run, output_root=str(tmp_path)
    )
    folder = endpoint.verified_path(tmp_path).parent
    receipt = online._reference(tmp_path, folder / "receipt.json")
    report = online.read_online_fit(
        receipt, output_root=str(tmp_path), manufactured=True
    )
    c = report["counts"]
    assert sorted(report["checkpoints"]) == [0, 2048] and report["endpoint"] == asdict(
        endpoint
    )
    assert (c["train_steps"], c["supervised_updates"], c["supervised_rows"]) == (
        2048,
        8,
        1024,
    )
    if algorithm == "sac":
        assert (
            c["actor_updates"]
            == c["joint_critic_updates"]
            == c["temperature_updates"]
            == 1536
        )
        assert c["replay_rows"] == 98304
    else:
        assert 0 < c["ppo_joint_updates"] <= 80
    assert (
        "historical V1"
        in json.loads((folder / "initialization.json").read_bytes())["support"]
    )
    with online.online_custody(tmp_path, pilot=True, manufactured=True):
        assert online.load_online(endpoint, algorithm=algorithm, device="cpu")(
            np.zeros(14, np.float32)
        ).shape == (2,)
    with (
        online.online_custody(tmp_path, manufactured=True),
        pytest.raises(ValueError, match="scope"),
    ):
        online.load_online(
            Artifact(**report["checkpoints"][0]), algorithm=algorithm, device="cpu"
        )


def test_pilot_rejects_dose_or_scope_mismatch_before_work(tmp_path, monkeypatch):
    from dataclasses import replace

    fit, factory, run = joined_fixture(tmp_path, "sac", "B", monkeypatch, pilot=True)
    exact = online._json(fit.execution_plan, tmp_path)
    for key, value in (
        ("prefit_batches", 2000),
        ("train_steps", 4096),
        ("checkpoints", [0, 1024, 2048]),
        ("scope", "f1-production"),
        ("device", "mps"),
    ):
        plan = ref(tmp_path, "changed-" + key, dict(exact, **{key: value}))
        run._spec["inputs"][plan.path] = plan.sha256
        with pytest.raises(ValueError):
            online.fit_online(
                replace(fit, execution_plan=plan),
                factory=factory,
                run=run,
                output_root=str(tmp_path),
            )
    run._spec["cells"]["sac.0.B"]["limits"]["supervised_updates"] = 9
    with pytest.raises(ValueError, match="Host registration"):
        online.fit_online(fit, factory=factory, run=run, output_root=str(tmp_path))
    assert not any(run.actual.values()) and not (run.outputs / "sac.0.B").exists()
