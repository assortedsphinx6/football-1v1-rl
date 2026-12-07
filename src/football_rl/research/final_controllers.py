"""Final fixed keepers, causal LA dispatch and saved R3 terminal/prefix readback.

Create a fresh fixed policy per Episode using episode.key("policy_action").
Only the recorder gets terminal info. Archive canonical(final_terminal["raw_prefix"])
and authenticate its SHA-256 separately for each LL/LA assignment.
"""

from dataclasses import asdict
import json
from statistics import NormalDist

import numpy as np

from ..config import PitchConfig
from ..env import FootballEnv, REWARDS, State, bounded_action, keeper_motion
from ..evaluation import greedy, positioning_keeper, stationary
from ..geometry import DISTANCE_SQ_ATOL, contact_fraction, field_crossing, first_event
from ..opponents import Steering
from .benchmark import sha
from .controllers import phase_action
from .final_contract import Episode, Policy
from .pressure import pressure_ttc
from .protocol import canonical, digest
from .shot import Release, noisy_target, shot_fixed_exit

PITCH = PitchConfig()
VECTORS = ("attacker", "attacker_v", "keeper", "keeper_v", "ball", "ball_v")
DETAILS = {
    "pre_release_interception": "interception",
    "on_target_save": "on_target_save",
    "off_target_contact": "off_target_contact",
    "natural_miss": "natural_miss",
    "goal": "goal",
    "truncated": "truncated",
}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _stream(key):
    return np.random.Generator(
        np.random.PCG64(np.frombuffer(bytes.fromhex(sha(key)), "<u4"))
    )


def _public(policy):
    def act(observation):
        obs = np.asarray(observation)
        _require(
            obs.shape == (14,)
            and obs.dtype == np.float32
            and np.isfinite(obs).all()
            and obs[12] in (0, 1),
            "Expected a native public observation",
        )
        # Detach even if the caller supplied a view into a larger private array.
        command = np.asarray(policy(obs.copy()))
        _require(
            command.dtype == np.float32
            and command.shape == (2,)
            and np.isfinite(command).all()
            and (np.abs(command) <= 1).all(),
            "Invalid submitted action",
        )
        return command

    return act


def fixed(name: str, *, policy_key: str) -> Policy:
    """Native desired velocity in the action box. Projection belongs to the actuator."""
    sha(policy_key)
    if name == "random":
        rng = _stream(policy_key)
        return _public(lambda obs: rng.uniform(-1, 1, size=2).astype(np.float32))
    if name == "stationary":
        return _public(stationary)
    if name == "greedy":
        return _public(greedy(PITCH))
    if name in ("rush", "angle"):
        return _public(positioning_keeper(PITCH, name))
    raise ValueError("Unknown registered heuristic")


def hybrid(learned: Policy, rush: Policy) -> Policy:
    """Same dispatch as R4 7a10757. The incoming observation owns the action."""
    return _public(lambda obs: phase_action(obs, learned, rush))


def classify(detail: str, terminated: bool, truncated: bool) -> str:
    """Map the release-qualified R3 detail. A generic native 'save' is ambiguous."""
    _require(
        type(terminated) is bool
        and type(truncated) is bool
        and terminated != truncated,
        "Expected one native terminal flag",
    )
    _require(
        isinstance(detail, str)
        and detail in DETAILS
        and truncated == (detail == "truncated"),
        "Unknown or inconsistent terminal detail",
    )
    return DETAILS[detail]


def _native_state(record):
    return State(
        **{**record, **{k: np.asarray(record[k], dtype=float) for k in VECTORS}}
    )


def _exact(left, right, label):
    _require(canonical(left) == canonical(right), label)


def _close(left, right, label):
    a, b = np.asarray(left), np.asarray(right)
    _require(a.shape == b.shape and np.allclose(a, b, atol=2e-12, rtol=0), label)


def _release_check(release, state, episode):
    for key, value in (
        ("origin", state.ball.tolist()),
        ("keeper", state.keeper.tolist()),
        ("keeper_v", state.keeper_v.tolist()),
        ("incoming_ball_v", state.ball_v.tolist()),
        ("time", state.time),
        ("steps", state.steps),
    ):
        _exact(release[key], value, "Release does not belong to incoming state")
    _close(release["depth"], PITCH.length - state.ball[0], "Release depth")
    intended = release["intended_y"]
    if episode.version == "v2":
        normal = NormalDist()
        u = _stream(episode.key("episode_shot")).random()
        z = normal.inv_cdf(normal.cdf(-3) + (normal.cdf(3) - normal.cdf(-3)) * u)
        _close(release["z"], z, "Release innovation differs from the assigned stream")
        realized = noisy_target(state.ball, PITCH.length, intended, 4, z)
    else:
        _require(release["z"] is None, "V1 consumed a shot innovation")
        realized = intended
    _close(release["realized_y"], realized, "Realized aim")


def _step(row, episode, scenario, steering, release, observation_env):
    """Recompute one saved step with native actuator and swept-event primitives."""
    pre, post = (_native_state(row[key]) for key in ("state", "next_state"))
    for state, key in ((pre, "observation"), (post, "next_observation")):
        observation_env.state = state
        _exact(
            observation_env._observation().tolist(),
            row[key],
            "Public/physical state mismatch",
        )
    command = np.asarray(row["submitted_action"])
    _require(
        command.shape == (2,)
        and np.isfinite(command).all()
        and (abs(command) <= 1).all()
        and np.array_equal(command, command.astype(np.float32)),
        "Invalid saved float32 command",
    )
    _require(pre.outcome == "ongoing" and post.steps == pre.steps + 1, "Step order")
    next_time = min(post.steps * PITCH.dt, PITCH.horizon)
    dt = next_time - pre.time
    _require(dt > 0, "Invalid incoming clock")
    rel = pre.ball - pre.keeper
    overlap = rel @ rel <= PITCH.reach**2 + DISTANCE_SQ_ATOL
    if overlap:
        outcome = "save" if pre.shot else "interception"
        fraction = 0.0
        _exact(
            {**row["state"], "steps": post.steps, "outcome": outcome},
            row["next_state"],
            "Starting overlap must terminate before release or motion",
        )
    else:
        mandatory = (
            PITCH.length - pre.ball[0] <= scenario["release_distance"]
            or pre.time >= PITCH.dribble_deadline
        )
        ttc = (
            pressure_ttc(pre, PITCH)
            if not pre.shot and not mandatory and episode.opponent == "pressure_actual"
            else None
        )
        shot = bool(pre.shot or mandatory or ttc is not None)
        _require(post.shot is shot, "Release ordering")
        target, ball_v = pre.target_y, pre.ball_v
        if shot and not pre.shot:
            _require(release is not None, "Missing release witness")
            _release_check(release, pre, episode)
            _require(
                release["reason"] == ("mandatory" if mandatory else "pressure")
                and release["trigger_ttc"] == ttc,
                "Release trigger mismatch",
            )
            target = release["realized_y"]
            direction = np.array([PITCH.length, target]) - pre.ball
            ball_v = scenario["shot_speed"] * direction / np.linalg.norm(direction)
            _close(release["velocity"], ball_v, "Release velocity")
        elif not shot and steering is not None:
            ball_v = steering.velocity(
                pre.time, pre.ball[1], scenario["dribble_speed"], PITCH.half_width, dt
            )
        _require(post.target_y == target, "Wrong physical target")
        end, keeper_v = keeper_motion(pre, bounded_action(command), PITCH, dt)
        delta = end - pre.keeper
        crossing = field_crossing(pre.ball, dt * ball_v, PITCH, target)
        fraction, outcome = first_event(
            contact_fraction(rel, dt * ball_v - delta, PITCH.reach), crossing, shot
        )
        ball = (
            crossing[2]
            if outcome in ("goal", "miss")
            else pre.ball + fraction * dt * ball_v
        )
        _close(post.ball, ball, "Ball position")
        _close(post.ball_v, ball_v, "Ball velocity")
        _close(post.attacker, pre.attacker if shot else ball, "Attacker position")
        _close(post.attacker_v, np.zeros(2) if shot else ball_v, "Attacker velocity")
        _close(post.keeper, pre.keeper + fraction * delta, "Keeper position")
        _close(
            post.keeper_v, keeper_v if fraction == 1 else delta / dt, "Keeper velocity"
        )
        _close(post.time, pre.time + fraction * dt, "Event time")
        if outcome == "ongoing" and next_time >= PITCH.horizon:
            outcome = "truncated"
    _require(
        post.outcome == outcome and row["reward"] == REWARDS[outcome],
        "Event or sparse reward mismatch",
    )
    _require(
        row["terminated"] is (outcome not in ("truncated", "ongoing"))
        and row["truncated"] is (outcome == "truncated"),
        "Event flags mismatch",
    )
    if outcome == "ongoing":
        _require(row["event_fraction"] is None, "Unexpected terminal fraction")
    else:
        _close(row["event_fraction"], fraction, "Terminal fraction")


def _prefix(raw, episode, observer):
    reset, rows, release = raw["reset"], raw["rows"], raw["release"]
    _exact(reset["episode"], asdict(episode), "Different registered assignment")
    _require(
        reset["policy_key"] == episode.key("policy_action")
        and reset["shot_key"] == episode.key("episode_shot"),
        "Exogenous stream identity",
    )
    scenario = reset["scenario"]
    _require(digest(canonical(scenario)) == reset["scenario_sha256"], "Scenario seal")
    draws = int(episode.version == "v2" and release is not None)
    _require(
        type(raw["shot_draws"]) is int and raw["shot_draws"] == draws,
        "Shot stream consumption",
    )
    _require(
        isinstance(rows, list) and 1 <= len(rows) <= 160,
        "Missing or oversized possession prefix",
    )
    steering = Steering(**reset["steering"]) if reset["steering"] is not None else None
    _require(
        (steering is not None) == (episode.opponent == "dribbling"),
        "Opponent steering state",
    )
    _close(
        rows[0]["state"]["attacker"],
        [scenario["start_x"], scenario["start_y"]],
        "Different reset geometry",
    )
    _require(
        rows[0]["state"]["time"] == 0 and rows[0]["state"]["steps"] == 0,
        "Missing reset prefix",
    )
    first = rows[0]["state"]
    _require(first["target_y"] is None, "Release target present at reset")
    _close(first["ball"], first["attacker"], "Reset possession")
    _close(first["keeper"], PITCH.keeper_start, "Reset keeper position")
    _close(first["keeper_v"], [0.0, 0.0], "Reset keeper velocity")
    initial = (
        [scenario["dribble_speed"], 0.0]
        if steering is None
        else steering.velocity(
            0.0,
            scenario["start_y"],
            scenario["dribble_speed"],
            PITCH.half_width,
            PITCH.dt,
        )
    )
    _close(first["ball_v"], initial, "Reset ball velocity")
    _close(first["attacker_v"], initial, "Reset opponent velocity")
    for i, row in enumerate(rows):
        _require(
            row["state"]["shot"] is False,
            "Observed flight included in possession prefix",
        )
        if i:
            _exact(
                rows[i - 1]["next_state"], row["state"], "Discontinuous physical prefix"
            )
        _step(row, episode, scenario, steering, release, observer)
    last = rows[-1]
    _require(
        last["next_state"]["shot"] is (release is not None),
        "Missing or spurious release",
    )
    _require(
        release is not None or last["terminated"] or last["truncated"],
        "Incomplete possession prefix",
    )
    return not (last["terminated"] or last["truncated"])


def verify_prefix_pair(
    ll: bytes, la: bytes, *, episode: Episode, ll_sha256: str, la_sha256: str
) -> str:
    """Check the two archived canonical raw prefixes against independent custody pins.

    episode is the independently bound start/occurrence. Return the common digest.
    Do not substitute two stored digest strings for the actual per-assignment bytes.
    """
    for raw, expected in ((ll, ll_sha256), (la, la_sha256)):
        _require(
            type(raw) is bytes and digest(raw) == sha(expected),
            "Unauthenticated raw prefix bytes",
        )
    _require(ll == la, "LL and LA raw possession prefixes differ")
    raw = json.loads(ll)
    _require(canonical(raw) == ll, "Noncanonical prefix")
    _prefix(raw, episode, FootballEnv(config=PITCH))
    return ll_sha256


def terminal_witness(info, terminated: bool, truncated: bool):
    """R7 recorder callback returning outcome, canonical raw-prefix digest, observed flight."""
    trace = info["final_terminal"]
    outcome = classify(trace["detail"], terminated, truncated)
    _require(
        trace["terminated"] is terminated and trace["truncated"] is truncated,
        "Terminal flag mismatch",
    )
    raw = trace["raw_prefix"]
    episode = Episode(**raw["reset"]["episode"])
    observer = FootballEnv(config=PITCH)  # public observation conversion only
    observed = _prefix(raw, episode, observer)
    prefix = digest(canonical(raw))
    _require(
        prefix == trace["possession_prefix"] and observed is trace["observed_flight"],
        "Prefix/phase mismatch",
    )
    _exact(raw["release"], trace["release"], "Conflicting release witnesses")
    release = trace["release"]
    native = trace["native_info"]["outcome"]
    if release is None:
        _require(
            trace["on_target"] is None and trace["shot_fixed"] is None,
            "Invented shot counterfactual",
        )
        expected = {"interception": "interception", "truncated": "truncated"}.get(
            native
        )
    else:
        geometry = Release(**{k: release[k] for k in Release.__dataclass_fields__})
        on_target = abs(geometry.realized_y) < PITCH.goal_half_width
        _require(trace["on_target"] is on_target, "Release geometry mismatch")
        exit_event, time, point = shot_fixed_exit(geometry, release["velocity"], PITCH)
        _exact(
            trace["shot_fixed"],
            dict(outcome=exit_event, time=float(time), point=list(map(float, point))),
            "Shot-fixed witness mismatch",
        )
        expected = {
            "save": "on_target_save" if on_target else "off_target_contact",
            "miss": "natural_miss",
            "goal": "goal",
            "truncated": "truncated",
        }.get(native)
    _require(
        outcome == expected
        and trace["state"]["outcome"] == native
        and info["outcome"] == native
        and info["base_reward"] == REWARDS[native],
        "Native outcome or sparse reward mismatch",
    )
    last = raw["rows"][-1]
    row = trace["terminal_row"]
    _exact(row["next_state"], trace["state"], "Terminal physical state")
    _exact(
        row["next_observation"],
        trace["terminal_observation"],
        "Terminal public observation",
    )
    _require(
        row["terminated"] is terminated and row["truncated"] is truncated,
        "Terminal transition flags",
    )
    if observed:
        flight = _native_state(row["state"])
        _require(
            flight.shot
            and flight.steps > release["steps"]
            and flight.target_y == release["realized_y"],
            "Terminal step does not follow the release",
        )
        _close(flight.time, flight.steps * PITCH.dt, "Flight decision clock")
        _close(flight.attacker, release["origin"], "Attacker moved after release")
        _close(flight.attacker_v, [0.0, 0.0], "Attacker velocity after release")
        _close(flight.ball_v, release["velocity"], "Flight direction changed")
        _close(
            flight.ball,
            np.array(release["origin"])
            + (flight.time - release["time"]) * flight.ball_v,
            "Terminal flight disconnected from release",
        )
        _step(row, episode, raw["reset"]["scenario"], None, release, observer)
    else:
        _exact(last, row, "Early terminal step differs from possession prefix")
    native_info = trace["native_info"]
    for key in ("steps", "time", "outcome", "shot"):
        _exact(native_info[key], trace["state"][key], "Native terminal state mismatch")
    _close(
        native_info["event_fraction"], row["event_fraction"], "Native event fraction"
    )
    _require(
        native_info["scenario_id"] == episode.physical_id
        and native_info["base_reward"] == row["reward"],
        "Native terminal assignment or reward",
    )
    return outcome, prefix, observed
