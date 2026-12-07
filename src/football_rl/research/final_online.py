"""Final online Trainer and Loader. R7 supplies the counted R3 factory and verified claim.

Fresh snapshots are native SB3 archives with an embedded fit identity. Historical
archives are identified by the frozen M3 digest. Bind online_custody(root) when
using the F1A Loader signature. Synthetic archives require manufactured=True.
Assessment uses separately loaded frozen snapshots. read_online_fit() verifies the
saved raw census and returns all checkpoint references without an environment.

Pilot plans add scope="f1-pilot", checkpoints=[0,2048], train_steps=2048 and
prefit_batches=8. These must agree with the registered Execution scope and limits.
Use online_custody(root, pilot=True) for pilot ZIPs. Full plans may omit these
fields. Their fixed checkpoints and 2,000-batch improved dose apply by default.

The prospective native plan binds cell, version, device, config and driver Artifacts,
environment/rng/view SHA-256 and the ordered reset schedule Artifact. R7 separately
pins that plan in Execution._spec and supplies post-claim metadata in final_context.
One output directory under run.outputs holds raw episode and debit ledgers, initial
tensors and RNGs, the supervised Adam (improved fits), the SAC warm-up witness, five
native ZIPs with checkpoint receipts, and a final receipt.json. CPU/GPU placement
belongs to the host registration. No scientific allocation is defined here.
"""

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random
from time import monotonic, process_time
from zipfile import ZipFile

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.base_class import BaseAlgorithm

from ..official import learner_state, rng_state
from ..ppo_actions import TransformedPolicy, TransformedPPO
from .benchmark import original_checkpoints, sha
from .final_contract import (
    Artifact,
    Factory,
    Fit,
    Policy,
    check_prefit,
    training_assignments,
)
from .lifecycle import Execution, write_new
from .protocol import canonical, digest, file_digest, safe_path

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/m3_official.json"
CONFIG_SHA = "ad054ab63c9de8fc16b48281a61e4786447e6248c821c9b41655764d706d6644"
CHECKPOINTS = (0, 10240, 20480, 51200, 102400)
PILOT_SCOPE = "f1-pilot"
PRODUCTION_SCOPE = "f1-production"
PILOT_CHECKPOINTS = (0, 2048)
PREFIT_SOURCE = {
    "ppo": "a109dde447affe57011562c3dc05c3c6fe88ed00",
    "sac": "98ef9303d850f331d132d80269579497581eab3b",
}
MODELS = {"ppo": TransformedPPO, "sac": SAC}
CUSTODY = ContextVar("final_online_custody")
REPLAY_FIELDS = (
    "observations",
    "actions",
    "next_observations",
    "dones",
    "timeouts",
    "rewards",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def config():
    raw = CONFIG.read_bytes()
    require(digest(raw) == CONFIG_SHA, "Official native recipe hash mismatch")
    return json.loads(raw)


@contextmanager
def online_custody(root, *, manufactured=False, pilot=False):
    require(Path(root).is_absolute(), "An absolute custody root is required")
    directory = Path(root).resolve(strict=True)
    require(directory.is_dir(), "Invalid online artifact root")
    token = CUSTODY.set((directory, manufactured, pilot))
    try:
        yield
    finally:
        CUSTODY.reset(token)


def training_vec_env(env):
    """Use the same Monitor and single DummyVecEnv as SB3's raw Gymnasium entry."""
    require(isinstance(env, gym.Env), "Expected the assigned Gymnasium environment")
    return BaseAlgorithm._wrap_env(env)


def _optimizers(model):
    if isinstance(model, SAC):
        return dict(
            actor_updates=model.actor.optimizer,
            joint_critic_updates=model.critic.optimizer,
            temperature_updates=model.ent_coef_optimizer,
        )
    return dict(ppo_joint_updates=model.policy.optimizer)


def _clock(opt):
    steps = {int(s["step"]) for s in opt.state.values()}
    require(len(steps) <= 1, "Divergent native Adam clocks")
    return next(iter(steps), 0)


def _hash(value):
    """Content hash of named tensors, including type, shape and optimizer fields."""
    h = sha256()

    def visit(x):
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().contiguous().numpy()
        if isinstance(x, np.ndarray):
            h.update(canonical(["array", x.dtype.str, list(x.shape)]))
            h.update(np.ascontiguousarray(x).tobytes())
        elif isinstance(x, dict):
            h.update(b"{")
            for k, v in sorted(x.items(), key=lambda item: str(item[0])):
                visit(k)
                visit(v)
            h.update(b"}")
        elif isinstance(x, (list, tuple)):
            h.update(b"[")
            for v in x:
                visit(v)
            h.update(b"]")
        else:
            h.update(canonical(x) + b"\n")

    visit(value)
    return h.hexdigest()


def _split(model):
    params = dict(model.policy.named_parameters())
    if isinstance(model, SAC):
        mean = ("actor.latent_pi.", "actor.mu.")
        scale = ("actor.log_std.",)
        critic = ("critic.",)
        target = ("critic_target.",)
    else:
        mean = ("mlp_extractor.policy_net.", "action_net.")
        scale = ("log_std",)
        critic = ("mlp_extractor.value_net.", "value_net.")
        target = ()
    groups = [
        {n: p for n, p in params.items() if n.startswith(prefix)}
        for prefix in (mean, scale, critic, target)
    ]
    require(
        set().union(*groups) == set(params) and all(groups[:3]),
        "Unknown native parameter owner",
    )
    return groups


def _probe(model):
    lo, hi = model.observation_space.low, model.observation_space.high
    fractions = (np.arange(56, dtype=np.float32).reshape(4, 14) % 11) / 10
    return torch.as_tensor(lo + (hi - lo) * fractions, device=model.device)


def _behavior(model):
    with torch.no_grad():
        obs = _probe(model)
        if isinstance(model, SAC):
            mu, scale, _ = model.actor.get_action_dist_params(obs)
            value = model.critic(obs, torch.zeros_like(mu))
        else:
            dist = model.policy.get_distribution(obs).distribution
            mu, scale = dist.mean, dist.stddev.log()
            value = model.policy.predict_values(obs)
        return dict(
            action=mu.tanh().cpu().tolist(),
            scale_outputs=_hash(scale),
            critic_outputs=_hash(value),
        )


def _replay(model):
    buf = model.replay_buffer
    n = buf.buffer_size if buf.full else buf.pos
    return _hash(
        dict(
            pos=buf.pos,
            full=buf.full,
            **{k: getattr(buf, k)[:n] for k in REPLAY_FIELDS},
        )
    )


def _witness(model):
    mean, scale, critic, target = _split(model)
    state = dict(
        fixed_obs=_hash(_probe(model)),
        actor_mean=_hash(mean),
        scale_parameters=_hash(scale),
        critic=_hash(critic),
        native_optimizer=_hash(
            {n: opt.state_dict() for n, opt in _optimizers(model).items()}
        ),
        **_behavior(model),
    )
    if isinstance(model, SAC):
        state.update(
            target_critic=_hash(target),
            temperature=_hash(model.log_ent_coef),
            log_temperature=model.log_ent_coef.detach().item(),
        )
    return state


def _start_state(model):
    witness = _witness(model)
    witness["native_rng_states"] = dict(
        rng_state(model), device_torch=_hash(_device_rng(model.device))
    )
    witness["native_rng"] = _hash(witness["native_rng_states"])
    witness["tensors"] = {k: _hash(v) for k, v in model.policy.state_dict().items()}
    if isinstance(model, SAC):
        witness["replay"] = _replay(model)
    return witness


def _dose(plan, condition, block):
    """F1B plans omit the production defaults. A pilot must seal its entire dose."""
    scope = plan.get("scope", PRODUCTION_SCOPE)
    require(scope in (PRODUCTION_SCOPE, PILOT_SCOPE), "Unknown native training scope")
    pilot = scope == PILOT_SCOPE
    checkpoints = PILOT_CHECKPOINTS if pilot else CHECKPOINTS
    batches = (8 if pilot else 2000) if condition in ("B", "D") else 0
    if pilot:
        require(
            condition in ("B", "D") and block == 0 and plan["device"] == "cpu",
            "Pilot requires an improved block-zero CPU fit",
        )
    expected = dict(
        checkpoints=list(checkpoints),
        train_steps=checkpoints[-1],
        prefit_batches=batches,
    )
    for key, value in expected.items():
        if pilot or key in plan:
            require(
                canonical(plan.get(key)) == canonical(value),
                "Wrong registered native dose: " + key,
            )
    return checkpoints, batches


def _check_prefit(algorithm, before, after, batches):
    if batches != 8:
        return check_prefit(algorithm, before, after, batches)
    protected = [
        "critic",
        "native_optimizer",
        "native_rng",
        "scale_parameters",
        "fixed_obs",
        "critic_outputs",
    ]
    protected += (
        ["target_critic", "temperature", "replay"]
        if algorithm == "sac"
        else ["scale_outputs"]
    )
    require(
        all(sha(before[k]) == sha(after[k]) for k in protected)
        and sha(before["actor_mean"]) != sha(after["actor_mean"])
        and after["supervised_updates"] == 8
        and after["supervised_rows"] == 1024,
        "Pilot prefit isolation or dose mismatch",
    )


def _prefit(model, algorithm, rows, seed, debit, optimizer_path=None, *, batches=2000):
    """Seeded uniform training-row sampler and separate native-source Adam."""
    before = _start_state(model)
    opts = _optimizers(model)
    require(all(not o.state for o in opts.values()), "Native Adam must start empty")
    params = _split(model)[0]
    draw_hash = sha256()
    slots = 0
    sampler = None
    if rows is not None:
        obs, action = (
            torch.as_tensor(rows[k], device=model.device) for k in ("obs", "action")
        )
        require(
            len(obs)
            and obs.shape == (len(obs), 14)
            and action.shape == (len(obs), 2)
            and obs.dtype == action.dtype == torch.float32
            and torch.isfinite(obs).all()
            and torch.isfinite(action).all()
            and action.abs().max() <= 1,
            "Invalid demonstration rows",
        )
        rng = np.random.default_rng(seed)
        sampler = dict(initial=rng.bit_generator.state)
        # SAC's accepted optimizer enumerated the actor. Adam creates slots only
        # for shared mean features and mu. The direct scale head receives no gradient.
        opt = torch.optim.Adam(
            model.actor.parameters() if algorithm == "sac" else params.values(),
            lr=0.0003,
        )
        for _ in range(batches):
            with debit(supervised_updates=1, supervised_rows=128):
                idx = rng.integers(len(obs), size=128)
                draw_hash.update(idx.astype("<i8", copy=False).tobytes())
                if algorithm == "sac":
                    mu = model.actor.get_action_dist_params(obs[idx])[0]
                else:
                    mu = model.policy.get_distribution(obs[idx]).distribution.mean
                loss = (
                    torch.nn.functional.mse_loss(mu.tanh(), action[idx])
                    if algorithm == "sac"
                    else (mu.tanh() - action[idx]).square().mean()
                )
                require(torch.isfinite(loss), "Nonfinite supervised loss")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        sampler["final"] = rng.bit_generator.state
        if optimizer_path is not None:
            with optimizer_path.open("xb") as f:
                torch.save(opt.state_dict(), f)
        slots = _clock(opt)
        require(
            slots == batches and set(opt.state) == set(params.values()),
            "Supervised gradient ownership",
        )
        opt.zero_grad(set_to_none=True)
    after = _start_state(model)
    after.update(supervised_updates=slots, supervised_rows=128 * slots)
    _check_prefit(algorithm, before, after, slots)
    require(
        before["critic_outputs"] == after["critic_outputs"],
        "Fixed-input critic output changed",
    )
    require(
        all(not o.state for o in opts.values())
        and all(p.grad is None for p in model.policy.parameters()),
        "Prefit leaked native gradients or optimizer state",
    )
    return dict(
        before=before,
        after=after,
        trainable=sorted(params),
        rows_sha256=draw_hash.hexdigest(),
        row_sampler=sampler,
        population_rows=0 if rows is None else len(rows["obs"]),
        implementation=PREFIT_SOURCE[algorithm],
    )


@contextmanager
def _preserve_rng():
    py, np_state, cpu = random.getstate(), np.random.get_state(), torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    mps = torch.mps.get_rng_state() if torch.backends.mps.is_available() else None
    try:
        yield
    finally:
        random.setstate(py)
        np.random.set_state(np_state)
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)
        if mps is not None:
            torch.mps.set_rng_state(mps)


def _construct(algorithm, env, rng, device):
    recipe = config()[algorithm]
    model = MODELS[algorithm](
        TransformedPolicy if algorithm == "ppo" else "MlpPolicy",
        training_vec_env(env),
        device=device,
        seed=rng["actor_init"],
        **recipe,
    )
    # A second native initialization supplies only value/critic tensors. This
    # separates the registered critic and actor streams without a custom initializer.
    with _preserve_rng():
        torch.manual_seed(rng["critic_init"])
        critic_source = type(model.policy)(
            model.observation_space,
            model.action_space,
            model.lr_schedule,
            **model.policy_kwargs,
        )
        if algorithm == "sac":
            model.critic.load_state_dict(critic_source.critic.state_dict())
            model.critic_target.load_state_dict(
                critic_source.critic_target.state_dict()
            )
        else:
            model.policy.mlp_extractor.value_net.load_state_dict(
                critic_source.mlp_extractor.value_net.state_dict()
            )
            model.policy.value_net.load_state_dict(critic_source.value_net.state_dict())
    model.get_env().seed(rng["reset_order"])
    model.action_space.seed(rng["policy_action"])
    return model


class _Episodes(gym.Wrapper):
    """Observe the counted factory without debiting it again."""

    def __init__(self, env, ledger, counts):
        super().__init__(env)
        self.ledger, self.counts = ledger, counts
        self.resets = self.steps = self.complete = self.tail = 0
        self.episode = None

    def reset(self, **kwargs):
        self.resets += 1
        self.episode = None
        try:
            obs, info = self.env.reset(**kwargs)
        except BaseException:
            self.ledger.write(
                canonical(
                    dict(event="reset_failed", ordinal=self.resets - 1, at=self.steps)
                )
                + b"\n"
            )
            raise
        require(
            self.counts["attempted_resets"] == self.resets,
            "Factory did not debit the assigned reset",
        )
        self.ledger.write(
            canonical(
                dict(
                    event="reset",
                    ordinal=self.resets - 1,
                    at=self.steps,
                    witness=info["final_reset"],
                )
            )
            + b"\n"
        )
        self.episode = info["final_reset"]["episode"]
        self.tail = 0
        return obs, info

    def step(self, action):
        result = self.env.step(action)
        self.steps += 1
        self.tail += 1
        require(
            self.counts["train_steps"] == self.steps,
            "Factory did not debit this transition",
        )
        _, _, term, trunc, info = result
        if term or trunc:
            self.complete += 1
            self.ledger.write(
                canonical(
                    dict(
                        event="terminal",
                        episode=self.episode,
                        steps=self.tail,
                        at=self.steps,
                        outcome=info["outcome"],
                        terminated=term,
                        truncated=trunc,
                    )
                )
                + b"\n"
            )
        return result


def _device_rng(device):
    if device.type == "cuda":
        return torch.cuda.get_rng_state(device)
    if device.type == "mps":
        return torch.mps.get_rng_state()
    return torch.get_rng_state()


def _set_device_rng(device, state):
    if device.type == "cuda":
        torch.cuda.set_rng_state(state, device)
    elif device.type == "mps":
        torch.mps.set_rng_state(state)
    else:
        torch.set_rng_state(state)


def _initial_rng(model):
    algorithm, words, pos, cached, normal = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=dict(
            generator=algorithm,
            words=words.tolist(),
            position=pos,
            cached=cached,
            normal=normal,
        ),
        torch_cpu=torch.get_rng_state(),
        torch_device=_device_rng(model.device),
        device=str(model.device),
        action_space=model.action_space.np_random.bit_generator.state,
        queued_env_seeds=list(model.get_env()._seeds),
    )


@contextmanager
def _replace_method(owner, name, method):
    # Restore the descriptor (or the original instance override) before serializing.
    had_override = name in vars(owner)
    original = getattr(owner, name)
    setattr(owner, name, method)
    try:
        yield
    finally:
        if had_override:
            setattr(owner, name, original)
        else:
            delattr(owner, name)


class _NativeWork:
    def __init__(self, model, seeds, debit):
        self.model, self.debit = model, debit
        random.seed(seeds["online_sampling"])
        np.random.seed(seeds["online_sampling"])
        torch.manual_seed(seeds["online_sampling"])
        self.sampling_rng = _device_rng(model.device)
        torch.manual_seed(seeds["policy_action"])
        self.replay_rows = 0

    def _counted(self, fn, name):
        def step(*args, **kwargs):
            with self.debit(**{name: 1}):
                return fn(*args, **kwargs)

        return step

    def learn(self, steps):
        model = self.model
        with ExitStack() as stack:
            for key, opt in _optimizers(model).items():
                stack.enter_context(
                    _replace_method(opt, "step", self._counted(opt.step, key))
                )
            if isinstance(model, SAC):
                buffer, train = model.replay_buffer, model.train
                sample = buffer.sample

                def counted_sample(batch_size, *args, **kwargs):
                    with self.debit(replay_rows=batch_size):
                        rows = sample(batch_size, *args, **kwargs)
                        self.replay_rows += batch_size
                        return rows

                def native_train(*args, **kwargs):
                    # Stochastic target and policy-loss samples use their own continuing
                    # Torch stream. Native rollout actions retain their independent stream.
                    action_rng = _device_rng(model.device)
                    _set_device_rng(model.device, self.sampling_rng)
                    try:
                        return train(*args, **kwargs)
                    finally:
                        self.sampling_rng = _device_rng(model.device)
                        _set_device_rng(model.device, action_rng)

                stack.enter_context(_replace_method(buffer, "sample", counted_sample))
                stack.enter_context(_replace_method(model, "train", native_train))
            model.learn(total_timesteps=steps, reset_num_timesteps=False)


@lru_cache
def _historical():
    return {
        pin: (algo, seed)
        for (algo, seed), pin in original_checkpoints(ROOT).items()
        if algo in MODELS
    }


def _on_device(actual, requested):
    requested = torch.device(requested)
    return actual.type == requested.type and (
        requested.index is None or actual.index == requested.index
    )


def _load(actor, algorithm, device):
    require(algorithm in MODELS, "Unknown online algorithm")
    try:
        root, manufactured, pilot = CUSTODY.get()
    except LookupError as error:
        raise ValueError("Bind online_custody(root) before loading") from error
    raw = actor.verified_path(root).read_bytes()
    require(digest(raw) == actor.sha256, "Actor bytes changed during read")
    with ZipFile(BytesIO(raw)) as archive:
        require(
            len(archive.namelist()) == len(set(archive.namelist())),
            "Duplicate SB3 archive entry",
        )
        data = json.loads(archive.read("data"))
        require(
            archive.read("_stable_baselines3_version").strip() == b"2.7.1",
            "SB3 serialization version",
        )
        target_files = (
            {"policy.optimizer.pth"}
            if algorithm == "ppo"
            else {
                "actor.optimizer.pth",
                "critic.optimizer.pth",
                "ent_coef_optimizer.pth",
            }
        )
        require(
            set(archive.namelist())
            >= target_files | {"policy.pth", "pytorch_variables.pth"},
            "Archive has incompatible optimizer layout",
        )
    meta = data.get("final_online_identity")
    if meta is None:
        require(
            _historical().get(actor.sha256) == (algorithm, data["seed"])
            and data["num_timesteps"] == 204800,
            "Unrecognized historical endpoint",
        )
    else:
        archived_pilot = meta.get("scope", PRODUCTION_SCOPE) == PILOT_SCOPE
        require(
            meta.get("scope", PRODUCTION_SCOPE) in (PILOT_SCOPE, PRODUCTION_SCOPE)
            and archived_pilot == pilot,
            "Actor scope differs from the requested deployment",
        )
        doses = PILOT_CHECKPOINTS if archived_pilot else CHECKPOINTS
        require(
            not archived_pilot
            or (
                meta["dose"] in doses
                and meta["block"] == 0
                and meta["condition"] in ("B", "D")
            ),
            "Unexpected pilot checkpoint identity",
        )
        require(
            meta["schema"] == "football-final-online-actor/v1"
            and meta["algorithm"] == algorithm
            and meta["dose"] == data["num_timesteps"]
            and type(meta["dose"]) is int
            and (
                (meta["kind"] == "study" and meta["dose"] in doses)
                or (
                    meta["kind"] == "fixture"
                    and manufactured
                    and 0 <= meta["dose"] <= 102400
                )
            )
            and meta["native_config"] == CONFIG_SHA
            and type(meta["block"]) is int
            and 0 <= meta["block"] < 4
            and meta["condition"] in ("A", "B", "C", "D")
            and meta["version"] == _version(meta["condition"])
            and meta["cell"] == f'{algorithm}.{meta["block"]}.{meta["condition"]}'
            and meta["actor_init"] == data["seed"],
            "Misidentified final actor",
        )
    with _preserve_rng():
        model = MODELS[algorithm].load(BytesIO(raw), device=device)
    expected = (
        SAC.policy_aliases["MlpPolicy"] if algorithm == "sac" else TransformedPolicy
    )
    require(
        type(model.policy) is expected
        and model.policy.net_arch == config()[algorithm]["policy_kwargs"]["net_arch"]
        and model.observation_space.shape == (14,)
        and model.action_space.shape == (2,)
        and model.action_space.dtype == np.float32
        and np.all(model.action_space.low == -1)
        and np.all(model.action_space.high == 1)
        and _on_device(model.device, device),
        "Incompatible policy architecture or device",
    )
    settings = config()[algorithm]
    for key, expected_value in settings.items():
        value = getattr(model, key)
        if key == "clip_range":
            value = value(1.0)
        elif key == "train_freq":
            require(value.unit.value == "step", "Invalid SAC collection schedule")
            value = value.frequency
        elif algorithm == "sac" and key == "policy_kwargs":
            expected_value = dict(expected_value, use_sde=settings["use_sde"])
        elif key == "target_entropy":
            expected_value = -2
        require(value == expected_value, "Archive differs from native recipe: " + key)
    require(
        model.observation_space.dtype == np.float32
        and np.array_equal(model.observation_space.low, config()["observation"]["low"])
        and np.array_equal(
            model.observation_space.high, config()["observation"]["high"]
        ),
        "Observation contract mismatch",
    )
    if meta is not None:
        require(
            len(meta["source"]) == 40
            and all(c in "0123456789abcdef" for c in meta["source"]),
            "Invalid actor source identity",
        )
        for key in ("plan", "rng_manifest"):
            sha(meta[key])
        if meta["condition"] in ("B", "D"):
            sha(meta["view"])
        else:
            require(meta["view"] is None, "Unexpected native-control dataset")
        current = _witness(model)
        for name in (
            "actor_mean",
            "scale_parameters",
            "critic",
            "native_optimizer",
            "target_critic",
            "temperature",
        ):
            if name in current:
                require(
                    current[name] == meta["witness"][name],
                    f"Loaded tensor mismatch: {name}",
                )
        np.testing.assert_allclose(
            current["action"], meta["witness"]["action"], rtol=1e-5, atol=1e-6
        )
    return model


def load_online(actor: Artifact, *, algorithm: str, device: str) -> Policy:
    model = _load(actor, algorithm, device)

    def policy(observation):
        obs = np.asarray(observation)
        require(
            obs.dtype == np.float32 and obs.shape == (14,) and np.isfinite(obs).all(),
            "Expected a finite public float32 14-vector",
        )
        action = model.predict(obs, deterministic=True)[0]
        require(
            action.dtype == np.float32
            and action.shape == (2,)
            and model.action_space.contains(action),
            "Invalid deterministic submitted action",
        )
        return action

    return policy


def _version(condition):
    return "v1" if condition in ("A", "B") else "v2"


def _reference(root, path):
    return Artifact(path.relative_to(root).as_posix(), file_digest(path))


def _json(ref, root):
    raw = ref.verified_path(root).read_bytes()
    require(digest(raw) == ref.sha256, "Input changed during read")
    return json.loads(raw)


def _snapshot(model, fit, root, folder, plan, seeds, work, env, source_commit, kind):
    dose = model.num_timesteps
    witness = _witness(model)
    clocks = {k: _clock(opt) for k, opt in _optimizers(model).items()}
    live_rng = rng_state(model)
    sampling = _hash(work.sampling_rng)
    action_rng = _hash(_device_rng(model.device))
    replay = None
    if isinstance(model, SAC):
        n = max(0, dose - 512)
        require(
            all(v == n for v in clocks.values())
            and model._n_updates == n
            and work.replay_rows == 64 * n
            and model.replay_buffer.pos == dose % model.buffer_size
            and model.replay_buffer.full == (dose >= model.buffer_size),
            "Native SAC exposure",
        )
        replay = _replay(model)
    require(
        env.steps == dose and env.resets == env.complete + int(dose > 0),
        "Actual training census",
    )
    model.final_online_identity = dict(
        schema="football-final-online-actor/v1",
        cell=plan["cell"],
        algorithm=fit.algorithm,
        kind=kind,
        scope=plan.get("scope", PRODUCTION_SCOPE),
        condition=fit.condition,
        block=fit.block,
        version=plan["version"],
        actor_init=seeds["actor_init"],
        source=source_commit,
        dose=dose,
        native_config=CONFIG_SHA,
        rng_manifest=fit.rng_manifest.sha256,
        view=plan["view_sha256"],
        plan=fit.execution_plan.sha256,
        witness=witness,
    )
    path = folder / f"actor-{dose}.zip"
    with path.open("xb") as f:
        model.save(f)
    ref = _reference(root, path)
    with online_custody(
        root, manufactured=kind == "fixture", pilot=plan.get("scope") == PILOT_SCOPE
    ):
        restored = _load(ref, fit.algorithm, str(model.device))
    require(
        _witness(restored) == witness
        and learner_state(restored) == learner_state(model),
        "Same-device snapshot reload changed learner or optimizer",
    )
    public = _probe(model).cpu().numpy()
    for x, y in zip(public, witness["action"], strict=True):
        np.testing.assert_allclose(
            restored.predict(x, deterministic=True)[0], y, rtol=1e-5, atol=1e-6
        )
    require(
        rng_state(model) == live_rng
        and _hash(work.sampling_rng) == sampling
        and _hash(_device_rng(model.device)) == action_rng
        and _witness(model) == witness,
        "Snapshot RNG isolation",
    )
    if replay is not None:
        require(_replay(model) == replay, "Snapshot replay isolation")
    receipt = dict(
        actor=asdict(ref),
        identity=model.final_online_identity,
        learner=learner_state(model),
        native_optimizer_clocks=clocks,
        sb3_updates=model._n_updates,
        native_rows=(
            work.replay_rows
            if replay is not None
            else clocks["ppo_joint_updates"] * model.batch_size
        ),
        replay_sha256=replay,
        native_rng=live_rng,
        sampling_torch=sampling,
        behavior_torch=_hash(_device_rng(model.device)),
        train_steps=env.steps,
        attempted_resets=env.resets,
        completed_episodes=env.complete,
        open_training_episodes=int(dose > 0),
        unfinished_steps=env.tail,
        current_episode=env.episode,
    )
    write_new(folder / f"checkpoint-{dose}.json", receipt)
    return ref


def _peak_bytes():
    import sys

    if sys.platform == "win32":
        import psutil

        return psutil.Process().memory_info().peak_wset
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else 1024 * peak)


def _rows(view, version, root):
    # R5 authenticates raw rows, the paired frozen view, split, labels and coverage.
    from .final_data import prefit_rows

    return prefit_rows(view, version=version, output_root=str(root))


def fit_online(
    fit: Fit, *, factory: Factory | None, run: Execution, output_root: str
) -> Artifact:
    """Return the fixed endpoint. All five immutable snapshots can be assessed separately."""
    require(
        fit.algorithm in MODELS
        and factory is not None
        and Path(output_root).is_absolute(),
        "Expected a counted factory and absolute custody root",
    )
    run.check_resources()
    root = Path(output_root).resolve(strict=True)
    require(
        run._spec["inputs"].get(fit.execution_plan.path) == fit.execution_plan.sha256,
        "Unregistered native fit plan",
    )
    plan = _json(fit.execution_plan, root)
    rng = _json(fit.rng_manifest, root)
    fit.environment_seal.verified_path(root)
    cell, version = f"{fit.algorithm}.{fit.block}.{fit.condition}", _version(
        fit.condition
    )
    view_sha = fit.dataset_view.sha256 if fit.dataset_view else None
    require(run._spec["kind"] in ("fixture", "study"), "Unknown execution kind")
    require(
        plan["schema"] == "football-final-online-plan/v1"
        and plan["cell"] == cell
        and cell in run.per_cell
        and not any(run.per_cell[cell].values())
        and plan["version"] == version
        and plan["environment_sha256"] == fit.environment_seal.sha256
        and plan["rng_sha256"] == fit.rng_manifest.sha256
        and plan["view_sha256"] == view_sha,
        "Fit, registered cell or input binding mismatch",
    )
    require(
        rng["schema"] == "football-final-online-rng/v1"
        and rng["algorithm"] == fit.algorithm
        and rng["block"] == fit.block
        and sha(rng["shot_domain"]) != sha(rng["policy_domain"]),
        "RNG fit binding mismatch",
    )
    scope = plan.get("scope", PRODUCTION_SCOPE)
    require(
        run._spec.get("scope", PRODUCTION_SCOPE) == scope,
        "Native plan and host scope differ",
    )
    checkpoints, batches = _dose(plan, fit.condition, fit.block)
    pilot = scope == PILOT_SCOPE
    if pilot:
        require(
            torch.get_num_threads() == 1, "Pilot requires one native numerical thread"
        )
        cell_spec = run._spec["cells"][cell]
        caps = cell_spec["limits"]
        require(
            caps["train_steps"] == checkpoints[-1]
            and caps["supervised_updates"] == batches
            and caps["supervised_rows"] == 128 * batches
            and cell_spec.get("snapshots", list(checkpoints)) == list(checkpoints),
            "Host registration differs from the native pilot dose",
        )
    seeds = rng["seeds"]
    roles = {
        "actor_init",
        "critic_init",
        "policy_action",
        "online_sampling",
        "prefit_row",
        "reset_order",
    }
    require(
        set(seeds) == roles
        and all(type(n) is int and 0 <= n < 2**32 for n in seeds.values())
        and len(set(seeds.values())) == len(roles),
        "Missing, reused or invalid RNG seeds",
    )
    schedule = Artifact(**plan["schedule"])
    assignments = training_assignments(
        version,
        _json(schedule, root),
        shot_domain=rng["shot_domain"],
        policy_domain=rng["policy_domain"],
    )
    provenance = {
        k: run.final_context[k]
        for k in (
            "registration_sha256",
            "release_sha256",
            "runtime_sha256",
            "host_id",
            "claim_id",
        )
    }
    provenance["source_commit"] = run._spec["source_commit"]
    require(
        not set(provenance).intersection(plan),
        "Post-claim fields in prospective native plan",
    )
    for k in ("registration_sha256", "release_sha256", "runtime_sha256"):
        sha(provenance[k])
    require(
        len(provenance["source_commit"]) == 40
        and all(c in "0123456789abcdef" for c in provenance["source_commit"])
        and provenance["host_id"]
        and provenance["claim_id"],
        "Invalid execution provenance",
    )
    require(
        not run.failed
        and run.pending is None
        and run.outputs.resolve().is_relative_to(root),
        "Run/output custody mismatch",
    )
    folder = safe_path(
        root, (run.outputs.resolve().relative_to(root) / cell).as_posix()
    )
    driver, recipe = (Artifact(**plan[k]) for k in ("driver", "config"))
    require(
        file_digest(driver.verified_path(root)) == file_digest(Path(__file__))
        and file_digest(recipe.verified_path(root)) == CONFIG_SHA,
        "Native implementation or configuration differs",
    )
    folder.mkdir()
    inputs = dict(
        environment=fit.environment_seal,
        rng_manifest=fit.rng_manifest,
        plan=fit.execution_plan,
        schedule=schedule,
        config=recipe,
        driver=driver,
    )
    if fit.dataset_view is not None:
        inputs["dataset_view"] = fit.dataset_view
    start, cpu = monotonic(), process_time()
    env = endpoint = None
    stage, last = "initialization", "claimed"
    failure = None
    try:

        def debit(**counts):
            return run.debit(cell, **counts)

        with (folder / "episodes.jsonl").open("xb", buffering=0) as ledger:
            env = _Episodes(
                factory(version, assignment=assignments.__next__),
                ledger,
                run.per_cell[cell],
            )
            model = _construct(fit.algorithm, env, seeds, plan["device"])
            require(
                _on_device(model.device, plan["device"]),
                "Native training device unavailable",
            )
            with (folder / "initial-native.pt").open("xb") as f:
                torch.save(
                    dict(
                        policy=model.policy.state_dict(),
                        rng=_initial_rng(model),
                        optimizers={
                            k: o.state_dict() for k, o in _optimizers(model).items()
                        },
                        temperature=(
                            model.log_ent_coef.detach()
                            if isinstance(model, SAC)
                            else None
                        ),
                    ),
                    f,
                )
            stage = "prefit"
            rows = None
            if fit.dataset_view is not None:
                fit.dataset_view.verified_path(root)
                if pilot:
                    from .final_data import pilot_prefit_rows

                    rows = pilot_prefit_rows(
                        fit.dataset_view, version=version, output_root=str(root)
                    )
                else:
                    rows = _rows(fit.dataset_view, version, root)
            witness = _prefit(
                model,
                fit.algorithm,
                rows,
                seeds["prefit_row"],
                debit,
                folder / "prefit-adam.pt",
                batches=batches,
            )
            require(
                witness["after"]["supervised_updates"] == batches,
                "Missing registered supervised dose",
            )
            witness.update(
                view=plan["view_sha256"],
                version=version,
                rng=asdict(fit.rng_manifest),
                support=(
                    (
                        "historical V1 training rows for pilot timing"
                        if pilot
                        else "version-specific improved train-only greedy/Rush rows"
                    )
                    if rows is not None
                    else None
                ),
            )
            write_new(folder / "initialization.json", witness)
            last = "post-prefit"
            work = _NativeWork(model, seeds, debit)
            with (folder / "online-rng.pt").open("xb") as f:
                torch.save(
                    dict(native=_initial_rng(model), online_torch=work.sampling_rng), f
                )
            for step in checkpoints:
                stage = "native-learning"
                if isinstance(model, SAC) and model.num_timesteps < 512 < step:
                    work.learn(512 - model.num_timesteps)
                    require(
                        model.replay_buffer.pos == 512
                        and not model.replay_buffer.full
                        and not any(_clock(o) for o in _optimizers(model).values()),
                        "Warm-up state",
                    )
                    write_new(
                        folder / "warmup.json",
                        dict(
                            dose=512,
                            replay=_replay(model),
                            learner=learner_state(model),
                            native_rng=rng_state(model),
                            current_episode=env.episode,
                        ),
                    )
                    last = "warmup-512"
                if step > model.num_timesteps:
                    work.learn(step - model.num_timesteps)
                require(model.num_timesteps == step, "Native checkpoint overshoot")
                stage = "checkpoint"
                endpoint = _snapshot(
                    model,
                    fit,
                    root,
                    folder,
                    plan,
                    seeds,
                    work,
                    env,
                    provenance["source_commit"],
                    run._spec["kind"],
                )
                last = f"checkpoint-{step}"
            measured = dict(
                train_steps=env.steps,
                attempted_resets=env.resets,
                completed_episodes=env.complete,
                replay_rows=work.replay_rows,
                supervised_updates=witness["after"]["supervised_updates"],
                supervised_rows=witness["after"]["supervised_rows"],
                **{k: _clock(o) for k, o in _optimizers(model).items()},
            )
            require(
                all(run.per_cell[cell].get(k, 0) == n for k, n in measured.items()),
                "Native/journal census",
            )
            require(endpoint is not None, "Missing endpoint")
            ledger.write(
                canonical(
                    dict(
                        event="tail", episode=env.episode, steps=env.tail, at=env.steps
                    )
                )
                + b"\n"
            )
        return endpoint
    except BaseException as error:
        failure = dict(
            stage=stage,
            last_confirmed_event=last,
            error=f"{type(error).__name__}: {error}",
        )
        raise
    finally:
        if env is not None:
            env.close()
        counts = dict.fromkeys(
            json.loads((ROOT / "configs/final_integration_v1.json").read_bytes())[
                "receipt_schema"
            ]["counts"],
            0,
        )
        for k in counts:
            counts[k] = run.per_cell[cell].get(k, 0)
        counts["open_training_episodes"] = int(
            env is not None and env.episode is not None and env.resets > env.complete
        )
        if run.pending and run.pending["cell"] == cell:
            counts["attempted_resets"] += run.pending["counts"].get(
                "attempted_resets", 0
            )
        with (
            run.journal.open("rb") as journal,
            (folder / "usage.jsonl").open("xb") as local,
        ):
            for line in journal:
                if json.loads(line)["cell"] == cell:
                    local.write(line)
        paths = {
            ("usage" if p.name == "usage.jsonl" else p.name): p
            for p in sorted(folder.iterdir())
            if p.is_file()
        }
        native_events = run.outputs / (
            "final-events-" + digest(canonical(cell)) + ".jsonl"
        )
        if native_events.is_file():
            paths["native_events"] = native_events
        write_new(
            folder / "receipt.json",
            dict(
                schema="football-final-receipt/v1",
                **provenance,
                cell=cell,
                status="failed" if failure else "completed",
                failure=failure,
                counts=counts,
                inputs={k: asdict(v) for k, v in inputs.items()},
                outputs={k: asdict(_reference(root, p)) for k, p in paths.items()},
                resources=dict(
                    wall_seconds=monotonic() - start,
                    cpu_seconds=process_time() - cpu,
                    peak_rss_bytes=_peak_bytes(),
                    output_bytes=sum(p.stat().st_size for p in paths.values()),
                ),
            ),
        )


def read_online_fit(receipt: Artifact, *, output_root: str, manufactured=False):
    """Authenticate saved endpoint, schedule, exposure and partial/complete disposition with zero fitting."""
    require(Path(output_root).is_absolute(), "An absolute custody root is required")
    root = Path(output_root).resolve(strict=True)
    record = _json(receipt, root)
    plan = _json(Artifact(**record["inputs"]["plan"]), root)
    pilot = plan.get("scope") == PILOT_SCOPE
    with online_custody(root, manufactured=manufactured, pilot=pilot):
        require(record["schema"] == "football-final-receipt/v1", "Unexpected receipt")
        for ref in record["inputs"].values():
            Artifact(**ref).verified_path(root)
        outputs = {k: Artifact(**v) for k, v in record["outputs"].items()}
        for ref in outputs.values():
            ref.verified_path(root)
        cell = record["cell"]
        algo, block, condition = cell.split(".")
        doses, batches = _dose(plan, condition, int(block))
        require(
            plan["cell"] == cell and algo in MODELS, "Checkpoint receipt cell mismatch"
        )
        # Authenticate raw begin/completed pairs separately from Adam clocks read from disk.
        pending = None
        counts = dict.fromkeys(record["counts"], 0)
        for line in outputs["usage"].verified_path(root).read_bytes().splitlines():
            event = json.loads(line)
            require(event["cell"] == cell, "Mixed per-cell usage")
            debit = event["counts"]
            if event["event"] == "begin":
                require(pending is None, "Nested usage")
                pending = debit
            else:
                require(
                    event["event"] == "completed" and pending == debit, "Unpaired usage"
                )
                for name, n in debit.items():
                    require(type(n) is int and n >= 0, "Invalid debit")
                    counts[name] += n
                pending = None
        require(
            record["resources"]["output_bytes"]
            == sum(ref.verified_path(root).stat().st_size for ref in outputs.values()),
            "Output byte census",
        )
        counts["attempted_resets"] += (pending or {}).get("attempted_resets", 0)
        if record["status"] != "completed":
            require(
                record["status"] == "failed"
                and record["failure"]
                and all(
                    counts[k] == v
                    for k, v in record["counts"].items()
                    if k != "open_training_episodes"
                ),
                "Failed cell accounting",
            )
            return dict(
                status="failed",
                last_confirmed_event=record["failure"]["last_confirmed_event"],
                pending=pending,
                counts=record["counts"],
                confirmed_tail_steps=(
                    counts["train_steps"]
                    - sum(
                        row["steps"]
                        for row in (
                            json.loads(line)
                            for line in outputs["episodes.jsonl"]
                            .verified_path(root)
                            .read_bytes()
                            .splitlines()
                        )
                        if row["event"] == "terminal"
                    )
                    if "episodes.jsonl" in outputs
                    else 0
                ),
            )
        require(
            pending is None and record["failure"] is None, "Unconfirmed final debit"
        )
        rows = [
            json.loads(l)
            for l in outputs["episodes.jsonl"]
            .verified_path(root)
            .read_bytes()
            .splitlines()
        ]
        resets = [r for r in rows if r["event"] == "reset"]
        terminals = [r for r in rows if r["event"] == "terminal"]
        tail = rows[-1]
        dose = counts["train_steps"]
        counts["open_training_episodes"] = len(resets) - len(terminals)
        require(
            tail["event"] == "tail"
            and len(resets) == counts["attempted_resets"]
            and len(terminals) == counts["completed_episodes"]
            and counts == record["counts"]
            and sum(r["steps"] for r in terminals) + tail["steps"]
            == tail["at"]
            == dose,
            "Unreconciled physical work",
        )
        checkpoints = {}
        for key, ref in outputs.items():
            if key.startswith("checkpoint-") and key.endswith(".json"):
                ck = _json(ref, root)
                step = ck["train_steps"]
                model_ref = Artifact(**ck["actor"])
                require(
                    key == f"checkpoint-{step}.json"
                    and outputs[f"actor-{step}.zip"] == model_ref,
                    "Snapshot pin mismatch",
                )
                model = _load(model_ref, algo, "cpu")
                identity = model.final_online_identity
                require(
                    identity == ck["identity"]
                    and identity["cell"] == cell
                    and identity["dose"] == step
                    and identity["plan"] == record["inputs"]["plan"]["sha256"]
                    and identity["source"] == record["source_commit"]
                    and ck["learner"] == learner_state(model)
                    and ck["native_optimizer_clocks"]
                    == {n: _clock(o) for n, o in _optimizers(model).items()},
                    "Snapshot identity or optimizer mismatch",
                )
                checkpoints[step] = ck
        require(
            0 in checkpoints
            and max(checkpoints) == dose
            and ((manufactured and not pilot) or sorted(checkpoints) == list(doses)),
            "Incomplete checkpoint schedule",
        )
        for key, value in checkpoints[dose]["native_optimizer_clocks"].items():
            require(counts[key] == value, "Optimizer work disagrees with raw journal")
        pre = _json(outputs["initialization.json"], root)
        initial = torch.load(
            outputs["initial-native.pt"].verified_path(root),
            map_location="cpu",
            weights_only=True,
        )
        require(
            {k: _hash(v) for k, v in initial["policy"].items()}
            == pre["before"]["tensors"]
            and all(not opt["state"] for opt in initial["optimizers"].values()),
            "Raw initial tensor or empty optimizer mismatch",
        )
        _check_prefit(algo, pre["before"], pre["after"], batches)
        require(
            pre["view"] == plan["view_sha256"]
            and pre["after"]["supervised_updates"] == counts["supervised_updates"]
            and pre["after"]["supervised_rows"] == counts["supervised_rows"],
            "Supervised exposure mismatch",
        )
        if condition in ("B", "D"):
            adam = torch.load(
                outputs["prefit-adam.pt"].verified_path(root),
                map_location="cpu",
                weights_only=True,
            )
            require(
                len(adam["state"]) == len(pre["trainable"])
                and {int(s["step"]) for s in adam["state"].values()} == {batches},
                "Saved supervised Adam",
            )
        require(
            counts["replay_rows"]
            == (checkpoints[dose]["native_rows"] if algo == "sac" else 0),
            "Replay census mismatch",
        )
        return dict(
            status="completed",
            counts=counts,
            endpoint=checkpoints[dose]["actor"],
            checkpoints={k: v["actor"] for k, v in sorted(checkpoints.items())},
        )
