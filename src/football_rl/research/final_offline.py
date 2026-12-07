"""Native fixed-dose F1 offline adapters.

The execution plan pins views A/B/C/D, one common three-block RNG manifest,
version-specific environments, config, driver, runtime and the exact cell.
The trusted host registration and claim arrive through run.final_context.
The RNG manifest contains blocks=[{actor_init,critic_init,offline_row}, ...].
fit_offline returns the native checkpoint Artifact. Sibling fit.json and
receipt.json bind initialization, sampler trajectory, optimization and custody.
Use 'with custody(absolute_root)' around load_offline for fresh or historical
native M4/R5 checkpoint bytes. No filename or current-directory inference.
"""

from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
from dataclasses import asdict
import hashlib
import io
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import torch

from .. import offline_learning as native
from ..env import FootballEnv, Scenario
from ..offline_data import CONFIG, array_hash, config, require
from . import final_data as data
from .final_contract import Artifact, Factory, Fit, Policy
from .lifecycle import Execution
from .protocol import canonical, fields, file_digest, integer

NATIVE_SOURCE = "7dd51616ff0f0a28a88e8bea99fb391cd29d4f96"
NATIVE_SHA = "ee8e6bf55cd7730e31c692b62433b6765e2943ae12fa6fd4cf8caf045e148523"
CONFIG_SHA = "6d2b9ac15ff98226d3d4d685ab5e4d7e7e7b4ec34986575d8111093fd7a55e9a"
_CUSTODY = ContextVar("final_offline_custody", default=None)
PROBE = np.stack([np.zeros(14), np.linspace(-1, 1, 14), np.linspace(1, -1, 14)]).astype(
    "<f4"
)
PROBE[:, 12] = [0, 1, 0]


def _config():
    require(
        file_digest(CONFIG) == CONFIG_SHA
        and file_digest(native.__file__) == NATIVE_SHA,
        "Native learner or configuration differs from the accepted source",
    )
    return config()["learning"]


@contextmanager
def custody(absolute_root):
    path = Path(absolute_root)
    require(
        path.is_absolute() and path.is_dir(),
        "Explicit absolute custody directory required",
    )
    token = _CUSTODY.set(path.resolve(strict=True))
    try:
        yield
    finally:
        _CUSTODY.reset(token)


@contextmanager
def _without_env():
    """Trap native construction/reset/step and both Gym dispatch paths in this single worker."""
    called = []

    def forbidden(*args, **kwargs):
        called.append(True)
        raise RuntimeError("Environment call in an offline fit")

    with ExitStack() as stack:
        for owner, name in (
            (FootballEnv, "__init__"),
            (FootballEnv, "reset"),
            (FootballEnv, "step"),
            (Scenario, "from_id"),
            (gym, "make"),
            (gym.envs.registration, "make"),
        ):
            stack.enter_context(patch.object(owner, name, forbidden))
        yield
        require(not called, "Suppressed environment call in offline fit")


def _training_view(fit, root, plan):
    """Require both pairs to reconstruct from their own collection on the same physical bank."""
    conditions = data.DESIGN["conditions"]
    fields(plan["views"], conditions)
    version, recipe = conditions[fit.condition]
    require(
        plan["cell"] == f"{fit.algorithm}.{fit.block}.{fit.condition}"
        and plan["views"][fit.condition] == asdict(fit.dataset_view)
        and plan["rng_manifest"] == asdict(fit.rng_manifest)
        and plan["environments"][version] == asdict(fit.environment_seal),
        "Fit input binding",
    )
    common_starts = None
    chosen = None
    for env, arms in (("v1", ("A", "B")), ("v2", ("C", "D"))):
        views = [data.read_json(root, Artifact(**plan["views"][arm])) for arm in arms]
        first = views[0]
        require(
            first["collection"] == views[1]["collection"]
            and first["assignment"] == views[1]["assignment"],
            "Views do not share the collection",
        )
        collection, assignment = (
            Artifact(**first[k]) for k in ("collection", "assignment")
        )
        union = data._read_union(root, collection, assignment)
        meta = union[0]
        require(
            meta["version"] == env and meta["factory"] == plan["environments"][env],
            "Environment seal mismatch",
        )
        require(
            common_starts is None or common_starts == meta["starts"],
            "Unpaired physical starts or splits",
        )
        common_starts = meta["starts"]
        for arm, view in zip(arms, views, strict=True):
            rebuilt, rows = data._derive(
                *union, conditions[arm][1], collection, assignment
            )
            require(
                canonical(rebuilt) == canonical(view),
                "Frozen view census or sampler mismatch",
            )
            if arm == fit.condition:
                chosen = rows
    return chosen


def _rng_block(root, ref, block, *, pilot=False):
    manifest = data.read_json(root, ref)
    require(
        manifest["schema"] == "football-final-offline-rng/v1"
        and len(manifest["blocks"]) == (1 if pilot else 3),
        "Incorrect number of offline RNG blocks",
    )
    all_seeds = []
    for entry in manifest["blocks"]:
        fields(entry, ("actor_init", "critic_init", "offline_row"))
        for seed in entry.values():
            integer(seed)
            require(seed < 2**63, "Seed outside native range")
            all_seeds.append(seed)
    require(len(set(all_seeds)) == len(all_seeds), "Overlapping offline RNG roles")
    return manifest["blocks"][block]


def _optimize(model, train, recipe, rng, batches, run, cell):
    """One shared native minibatch per update. Bounded tests call this kernel directly."""
    size = data.DESIGN["batch_size"]
    tensors = {
        k: torch.from_numpy(train[k])
        for k in ("obs", "action", "next_obs", "terminated", "reward")
    }
    prob = (
        data.probabilities(train["episode"], recipe) if recipe == "improved" else None
    )
    stream = hashlib.sha256()
    batch_hashes = []
    roles = dict(
        actor="actor_updates",
        value="value_updates",
        joint_critics="joint_critic_updates",
    )

    def counted_step(step, counter):
        def measured(*args, **kwargs):
            with run.debit(cell, **{counter: 1}):
                return step(*args, **kwargs)

        return measured

    with ExitStack() as stack:
        for name, optimizer in model.optimizers.items():
            stack.enter_context(
                patch.object(
                    optimizer, "step", counted_step(optimizer.step, roles[name])
                )
            )
        for _ in range(batches):
            with run.debit(cell, offline_rows=size):
                idx = rng.choice(len(train["episode"]), size, replace=True, p=prob)
                encoded = idx.astype("<i8").tobytes()
                stream.update(encoded)
                batch_hashes.append(hashlib.sha256(encoded).hexdigest())
            model.update({k: v[idx] for k, v in tensors.items()})
    require(set(model.counters().values()) == {batches}, "Native optimizer clocks")
    return stream.hexdigest(), batch_hashes


@torch.no_grad()
def _actions(actor, device):
    # Invoke exactly the same one-observation policy path used at deployment.
    return np.stack(
        [actor(torch.from_numpy(x).to(device)).cpu().numpy() for x in PROBE]
    )


def _checkpoint(root, folder, model, fit, rng, scope):
    path = folder / "checkpoint.pt"
    payload = dict(
        schema="football-final-offline-checkpoint/v1",
        scope=scope,
        method=model.method,
        config_sha256=CONFIG_SHA,
        fit=asdict(fit),
        state=model.state_dict(),
        optimizers={k: v.state_dict() for k, v in model.optimizers.items()},
        row_rng=rng.bit_generator.state,
        model_sha256=native.tensor_hash(model),
        probe_actions=_actions(model.actor, "cpu").tolist(),
    )
    with path.open("xb") as f:
        torch.save(payload, f)
    return data.reference(root, path)


def fit_offline(
    fit: Fit, *, factory: Factory | None, run: Execution, output_root: str
) -> Artifact:
    return _fit(fit, factory=factory, run=run, output_root=output_root, pilot=False)


def fit_pilot(
    fit: Fit, *, factory: Factory | None, run: Execution, output_root: str
) -> Artifact:
    """Registered eight-batch timing slice. Every input and debit is local to the pilot."""
    return _fit(fit, factory=factory, run=run, output_root=output_root, pilot=True)


def _fit(fit, *, factory, run, output_root, pilot):
    require(
        factory is None and fit.algorithm in ("bc", "iql"),
        "Offline fit cannot accept a factory",
    )
    root = data.custody_root(output_root)
    plan = data._registered_plan(root, fit.execution_plan, run)
    scope = "f1-pilot" if pilot else "f1-production"
    # Historical F1B manufactured fixtures predate scope. A live pilot can never
    # fall through to the production reader or its scientific dose.
    trusted_scope = run._spec.get(
        "scope", "f1-production" if run._spec.get("kind") == "fixture" else None
    )
    require(
        trusted_scope == scope and plan.get("scope", "f1-production") == scope,
        "Offline execution scope mismatch",
    )
    version, recipe = data.DESIGN["conditions"][fit.condition]
    batches = 8 if pilot else data.DESIGN["offline_batches"]
    require(
        plan.get("offline_batches", batches if not pilot else None) == batches,
        "Offline dose mismatch",
    )
    if pilot:
        require(
            fit.block == 0
            and fit.condition in ("B", "D")
            and plan["cell"] == f"{fit.algorithm}.0.{fit.condition}"
            and plan["views"]["B"] == plan["views"]["D"] == asdict(fit.dataset_view)
            and plan["rng_manifest"] == asdict(fit.rng_manifest)
            and plan["environments"][version] == asdict(fit.environment_seal),
            "Unregistered compact pilot inputs",
        )
    inputs = {
        k: getattr(fit, k)
        for k in ("environment_seal", "rng_manifest", "dataset_view", "execution_plan")
    }
    folder = data.safe_path(
        root, f"offline/{fit.algorithm}.{fit.block}.{fit.condition}"
    )
    with (
        data.stage(root, folder, plan, run, inputs) as outputs,
        _without_env(),
    ):
        cfg = _config()
        train = (
            data.pilot_prefit_rows(fit.dataset_view, version=version, output_root=root)
            if pilot
            else _training_view(fit, root, plan)
        )
        seed = _rng_block(root, fit.rng_manifest, fit.block, pilot=pilot)
        torch.set_num_threads(cfg["torch_threads"])
        model = native.Learner(
            fit.algorithm,
            seed["actor_init"],
            dict(cfg, critic_seed_base=seed["critic_init"] - seed["actor_init"]),
        )
        initial = {
            k: native.tensor_hash(getattr(model, k))
            for k in (
                ("actor",)
                if fit.algorithm == "bc"
                else ("actor", "critics", "value", "targets")
            )
        }
        rng = np.random.default_rng(seed["offline_row"])
        initial_rng = rng.bit_generator.state
        sampled, batch_hashes = _optimize(
            model, train, recipe, rng, batches, run, plan["cell"]
        )
        checkpoint = _checkpoint(root, folder, model, fit, rng, scope)
        with custody(root):
            deployed = load_offline(checkpoint, algorithm=fit.algorithm, device="cpu")
            require(
                np.array_equal(
                    np.stack([deployed(x) for x in PROBE]), _actions(model.actor, "cpu")
                ),
                "Checkpoint reload differs from native endpoint",
            )
        report = data.save(
            root,
            folder / "fit.json",
            dict(
                schema="football-final-offline-fit/v1",
                native_source=NATIVE_SOURCE,
                scope=scope,
                data_source_version="v1" if pilot else version,
                fit=asdict(fit),
                version=version,
                recipe=recipe,
                seeds=seed,
                initial=initial,
                initial_row_rng=initial_rng,
                final_row_rng=rng.bit_generator.state,
                batches=batches,
                rows=batches * data.DESIGN["batch_size"],
                adam=model.counters(),
                row_indices_sha256=sampled,
                batch_indices_sha256=batch_hashes,
                expanded_training_sha256=array_hash(train),
                model_sha256=native.tensor_hash(model),
                actor_sha256=native.tensor_hash(model.actor),
                checkpoint=asdict(checkpoint),
                environment_calls=0,
            ),
        )
        outputs.update(checkpoint=asdict(checkpoint), fit=asdict(report))
    return checkpoint


def load_offline(actor: Artifact, *, algorithm: str, device: str) -> Policy:
    root = _CUSTODY.get()
    require(
        root is not None and algorithm in ("bc", "iql"),
        "Bind custody and select BC or IQL",
    )
    # Deserialize the exact checked bytes, never reopen an authenticated path.
    payload = torch.load(
        io.BytesIO(data.read_bytes(root, actor)), map_location="cpu", weights_only=True
    )
    fresh = "schema" in payload
    if fresh:
        require(
            payload["schema"] == "football-final-offline-checkpoint/v1",
            "Unknown checkpoint schema",
        )
    require(
        payload.get("method", algorithm) == algorithm
        and payload.get("config_sha256", CONFIG_SHA) == CONFIG_SHA,
        "Checkpoint algorithm or configuration mismatch",
    )
    model = native.Learner(algorithm, 0, _config()).eval()
    model.load_state_dict(payload["state"], strict=True)
    require(
        all(torch.isfinite(p).all() for p in model.parameters()),
        "Nonfinite historical/native weights",
    )
    cpu_actions = _actions(model.actor, "cpu")
    if fresh:
        require(
            native.tensor_hash(model) == payload["model_sha256"]
            and np.array_equal(cpu_actions, payload["probe_actions"]),
            "Native checkpoint deterministic parity",
        )
    policy = model.actor.to(device)
    require(
        np.allclose(_actions(policy, device), cpu_actions, rtol=1e-6, atol=1e-6),
        "Deployment device parity",
    )

    @torch.no_grad()
    def act(observation):
        x = data._vector(observation, (14,))
        return policy(torch.from_numpy(x).to(device)).cpu().numpy().copy()

    return act
