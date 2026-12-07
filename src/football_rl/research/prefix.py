"""Portable command records and local-only branches for registered critic panels."""

from copy import deepcopy
from dataclasses import asdict, is_dataclass
from hashlib import sha256

import numpy as np

from .protocol import canonical, digest, integer


def _native(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if is_dataclass(value):
        return _native(asdict(value))
    if isinstance(value, dict):
        return {key: _native(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_native(item) for item in value]
    return value


def witness(counted):
    """Joint-ranking's exact baseline-v1 witness. Reject unknown hook state."""
    env = counted.env
    if env.variant.name != "baseline-v1" or env.feint is not None:
        raise ValueError("Unregistered state representation")
    return _native(
        dict(
            variant=env.variant,
            config=vars(env.config),
            physics="baseline-v1",
            scenario=env.scenario,
            scenario_id=env.scenario_id,
            opponent=env.opponent_id,
            steering=env.steering,
            state=env.state,
            release=env.release,
            incoming_ball_v=env.incoming_ball_v,
            trigger_ttc=env.trigger_ttc,
            feint=env.feint,
            contact_enabled=env.contact_enabled,
            observation=env._observation(),
            info=counted.last_info,
            prefix_sha256=counted.possession_prefix.hexdigest(),
            generators=[
                x.np_random.bit_generator.state
                for x in (env, env.action_space, env.observation_space)
            ],
        )
    )


def _command(value):
    raw = np.asarray(value)
    if raw.shape != (2,) or raw.dtype.kind not in "fiu" or not np.isfinite(raw).all():
        raise ValueError("Invalid submitted command")
    return raw.astype("<f8").tolist()


def reconstruct(env, row, expected_row_sha256):
    """Recreate R2's command prefix inside the receiving study's counted cell.

    expected_row_sha256 comes from the separately sealed producer manifest. Its
    registration pins both drivers and the simulator. The result stays process-local.
    """
    record = dict(row)
    if (
        record.pop("record_sha256") != expected_row_sha256
        or digest(canonical(record)) != expected_row_sha256
        or digest(canonical(record["state"])) != record["state_sha256"]
        or record["reset_options"] != {"scenario_id": record["sid"]}
        or record["opponent"] != env.env.variant.opponent
        or record["state"]["physics"] != env.env.variant.name
    ):
        raise ValueError("Unauthenticated or incompatible prefix")
    seed = record["reset_seed"]
    integer(seed)
    commands = [_command(a) for a in record["commands"]]
    obs, _ = env.reset(seed=seed, options=record["reset_options"])
    for i, space in enumerate((env.action_space, env.observation_space), start=1):
        space.seed(int(np.random.SeedSequence([seed, i]).generate_state(1)[0]))
    trace = sha256()
    for value in commands:
        cmd = np.asarray(value, dtype="<f4")
        trace.update(np.asarray(obs, dtype="<f4").tobytes())
        trace.update(cmd.tobytes())
        obs, _, term, trunc, _ = env.step(cmd)
        if term or trunc:
            raise ValueError("Prefix ended at a terminal transition")
    trace.update(np.asarray(obs, dtype="<f4").tobytes())
    phase = "flight" if env.env.state.shot else "possession"
    if (
        phase != record["phase"]
        or trace.hexdigest() != record["trace_sha256"]
        or digest(canonical(witness(env))) != record["state_sha256"]
    ):
        raise ValueError("Native state, phase or public prefix diverged")
    return env.snapshot()


def suffix(
    env, token, first_command, continuation, policy_state, policy_rng, max_steps
):
    """Continuation receives only its own state/RNG and the next public observation.

    Each branch starts from an independent copy of the supplied policy context.
    Return every native transition for the caller's registered hard/soft estimand.
    """
    integer(max_steps, 1)
    state, rng = deepcopy(policy_state), deepcopy(policy_rng)
    env.restore(token)
    command = first_command
    transitions = []
    for _ in range(max_steps):
        submitted = _command(command)
        observation, reward, terminated, truncated, info = env.step(submitted)
        transitions.append(
            (submitted, observation.copy(), reward, terminated, truncated, info)
        )
        if terminated or truncated or len(transitions) == max_steps:
            break
        command, state = continuation(observation.copy(), state, rng)
    return transitions, state, rng
