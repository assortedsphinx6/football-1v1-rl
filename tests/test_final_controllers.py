"""Manufactured public inputs, R3 wire examples and joined native factory fixtures.

The factory tests run with the R3 final_env module installed in the common tree.
They replace Scenario.from_id before reset. No physical start is sampled.
"""

from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import inspect
from pathlib import Path
import sys

import numpy as np
import pytest

from football_rl.config import PitchConfig
from football_rl.env import FootballEnv, Scenario, State, bounded_action, project_motion
from football_rl.evaluation import greedy, positioning_keeper, random_keeper, stationary
from football_rl.research.final_assessment import metrics
from football_rl.research.final_contract import Episode
from football_rl.research.final_controllers import (
    classify,
    fixed,
    hybrid,
    terminal_witness,
    verify_prefix_pair,
)
from football_rl.research.protocol import canonical, digest

SHOT = sha256(b"F1B R4 manufactured shot").hexdigest()
POLICY = sha256(b"F1B R4 manufactured policy").hexdigest()
PITCH = PitchConfig()
ZERO = np.zeros(2, np.float32)
LEARNED = np.array([0.875, -0.375], np.float32)


def assigned(opponent="direct", occurrence=0):
    version = "v1" if opponent in ("direct", "dribbling", "adaptive") else "v2"
    return Episode(version, opponent, 3, occurrence, SHOT, POLICY)


def frames():
    env = FootballEnv()
    for shot, by, vx, vy in (
        (False, 2.0, 5.0, 0.0),
        (False, -4.0, 4.0, -2.0),
        (True, 1.0, 18.0, 5.0),
        (True, -2.0, 22.0, -10.0),
    ):
        ball = np.array([15.2, by])
        env.state = State(
            ball.copy(),
            ZERO.copy() if shot else np.array([vx, vy]),
            np.array([22.0, -1.0]),
            np.array([-3.0, 1.0]),
            ball,
            np.array([vx, vy]),
            shot=shot,
            time=0.1,
            steps=2,
        )
        yield env._observation()


@pytest.mark.parametrize("name", ["stationary", "random", "greedy", "rush", "angle"])
def test_fixed_native_submissions_and_actuator(name):
    key = assigned().key("policy_action")
    words = [
        int.from_bytes(bytes.fromhex(key)[i : i + 4], "little") for i in range(0, 32, 4)
    ]
    # Native random_keeper folds both seed arguments into a single SeedSequence.
    # Split the registered entropy into two word arrays to compare identical streams.
    native = {
        "stationary": stationary,
        "greedy": greedy(PITCH),
        "rush": positioning_keeper(PITCH, "rush"),
        "angle": positioning_keeper(PITCH, "angle"),
        "random": random_keeper(words[:4], words[4:]),
    }[name]
    policy = fixed(name, policy_key=key)
    for obs in frames():
        wanted, command = native(obs.copy()), policy(obs)
        assert command.dtype == np.float32 and command.shape == (2,)
        assert command.tobytes() == wanted.tobytes()
        for value in (command, wanted):
            assert np.linalg.norm(bounded_action(value)) <= 1 + 1e-12
        k = np.array([24.49, 0.25])
        v = np.array([1.0, -0.2])
        a = project_motion(k, v, bounded_action(command), PITCH, PITCH.dt)
        b = project_motion(k, v, bounded_action(wanted), PITCH, PITCH.dt)
        np.testing.assert_array_equal(a, b)


def test_random_is_fresh_independent_and_unprojected():
    ep = assigned()
    key = ep.key("policy_action")
    obs = next(frames())
    a, b = (fixed("random", policy_key=key) for _ in range(2))

    def sequence(policy):
        return np.stack([policy(obs) for _ in range(24)])

    expected = sequence(a)
    other = fixed("random", policy_key=assigned(occurrence=1).key("policy_action"))
    assert not np.array_equal(expected, sequence(other))
    assert np.array_equal(expected, sequence(b))
    assert np.any(np.linalg.norm(expected, axis=1) > 1)
    assert np.all(abs(expected) <= 1)
    changed_shot = Episode(
        ep.version,
        ep.opponent,
        ep.physical_id,
        ep.occurrence,
        "e" * 64,
        ep.policy_domain,
    )
    assert np.array_equal(
        sequence(fixed("random", policy_key=changed_shot.key("policy_action"))),
        expected,
    )
    with pytest.raises(ValueError):
        fixed("random", policy_key="unregistered")


def test_phase_switch_receives_only_detached_public_observation():
    calls = []

    def observe(which, obs):
        assert type(obs) is np.ndarray and obs.shape == (14,) and obs.base is None
        calls.append((which, obs[12]))
        obs[0] = 0
        return LEARNED if which == "learned" else ZERO

    dispatch = hybrid(lambda o: observe("learned", o), lambda o: observe("rush", o))
    obs = next(frames())
    private = np.r_[obs, np.float32(0.75)]
    for phase, expected in ((0, LEARNED), (1, ZERO)):
        private[12] = phase
        assert np.array_equal(dispatch(private[:14]), expected)
        assert private[0] == obs[0]
    assert calls == [("learned", 0), ("rush", 1)]
    assert list(inspect.signature(dispatch).parameters) == ["observation"]


@pytest.mark.parametrize(
    "obs",
    [
        np.zeros(15, np.float32),
        np.zeros(14, np.float64),
        np.array([0.0] * 12 + [0.4, 0.0], np.float32),
        np.full(14, np.nan, np.float32),
    ],
)
def test_rejects_nonpublic_input(obs):
    with pytest.raises(ValueError):
        fixed("stationary", policy_key=POLICY)(obs)


@pytest.mark.parametrize(
    "command",
    [
        np.zeros(2),
        np.zeros(3, np.float32),
        np.array([1.01, 0], np.float32),
        np.array([0, np.nan], np.float32),
    ],
)
def test_preserves_submitted_action_contract(command):
    with pytest.raises(ValueError):
        hybrid(lambda _: command, lambda _: ZERO)(next(frames()))


DETAIL = {
    "pre_release_interception": "interception",
    "on_target_save": "on_target_save",
    "off_target_contact": "off_target_contact",
    "natural_miss": "natural_miss",
    "goal": "goal",
    "truncated": "truncated",
}


@pytest.mark.parametrize("detail,outcome", DETAIL.items())
def test_six_native_outcomes_and_flags(detail, outcome):
    trunc = detail == "truncated"
    assert classify(detail, not trunc, trunc) == outcome
    for flags in ((False, False), (True, True), (trunc, not trunc)):
        with pytest.raises(ValueError):
            classify(detail, *flags)


def test_outcome_denominators_and_unqualified_contact():
    values = metrics(list(DETAIL.values()))
    assert values["active_defense"] == 2 / 6 and values["confirmed_prevention"] == 4 / 6
    assert (
        values["mean_sparse_return"] == 0.5
        and values["resolved_only_prevention"] == 4 / 5
    )
    for detail in ("save", "miss", "interception", "ongoing", ""):
        with pytest.raises(ValueError):
            classify(detail, True, False)
    with pytest.raises(ValueError):
        classify("goal", 1, 0)


def overlap_fixture():
    """Portable canonical R3 raw prefix. A start overlap ends before any release."""
    ep = assigned()
    scenario = asdict(Scenario(23.5, 0.0, 4.0, 20.0, 8.0, 0.3))
    reset = dict(
        episode=asdict(ep),
        scenario=scenario,
        steering=None,
        scenario_sha256=digest(canonical(scenario)),
        shot_key=ep.key("episode_shot"),
        policy_key=ep.key("policy_action"),
    )
    state = dict(
        attacker=[23.5, 0.0],
        attacker_v=[4.0, 0.0],
        keeper=[23.5, 0.0],
        keeper_v=[0.0, 0.0],
        ball=[23.5, 0.0],
        ball_v=[4.0, 0.0],
        shot=False,
        target_y=None,
        time=0.0,
        steps=0,
        outcome="ongoing",
    )
    public = np.array(
        [
            23.5 / 25,
            0.0,
            4 / 6,
            0.0,
            23.5 / 25,
            0.0,
            0.0,
            0.0,
            23.5 / 25,
            0.0,
            4 / 25,
            0.0,
            0.0,
            0.0,
        ],
        np.float32,
    ).tolist()
    row = dict(
        state=state,
        observation=public,
        submitted_action=LEARNED.tolist(),
        next_state=dict(state, steps=1, outcome="interception"),
        next_observation=public.copy(),
        reward=1.0,
        terminated=True,
        truncated=False,
        event_fraction=0.0,
    )
    return dict(reset=reset, rows=[row], release=None, shot_draws=0)


def test_authenticated_raw_prefix_and_early_terminal():
    raw = canonical(overlap_fixture())
    assert (
        digest(raw)
        == "88589563091cfae7fb687b78d422d161aaca7edec07ffba4bccb071d5618717a"
    )
    assert verify_prefix_pair(
        raw, raw, episode=assigned(), ll_sha256=digest(raw), la_sha256=digest(raw)
    ) == digest(raw)
    with pytest.raises(ValueError):
        verify_prefix_pair(
            raw,
            raw,
            episode=assigned(occurrence=1),
            ll_sha256=digest(raw),
            la_sha256=digest(raw),
        )
    with pytest.raises(ValueError):
        verify_prefix_pair(
            digest(raw),
            digest(raw),
            episode=assigned(),
            ll_sha256=digest(raw),
            la_sha256=digest(raw),
        )


@pytest.mark.parametrize(
    "change",
    [
        "state",
        "observation",
        "action",
        "next",
        "reward",
        "flags",
        "fraction",
        "stream",
        "draws",
        "release",
        "short",
    ],
)
def test_rejects_tampered_raw_prefix(change):
    raw = overlap_fixture()
    original = canonical(raw)
    row = raw["rows"][0]
    if change == "state":
        row["state"]["keeper"][0] += 0.01
    if change == "observation":
        row["observation"][4] += 0.1
    if change == "action":
        row["submitted_action"][0] = 0.125
    if change == "next":
        row["next_observation"][12] = 1.0
    if change == "reward":
        row["reward"] = 0.0
    if change == "flags":
        row["truncated"] = True
    if change == "fraction":
        row["event_fraction"] = 0.1
    if change == "stream":
        raw["reset"]["shot_key"] = "0" * 64
    if change == "draws":
        raw["shot_draws"] = 1
    if change == "release":
        raw["release"] = {"realized_y": 0.1}
    if change == "short":
        raw["rows"] = []
    changed = canonical(raw)
    with pytest.raises(ValueError):
        verify_prefix_pair(
            original,
            changed,
            episode=assigned(),
            ll_sha256=digest(original),
            la_sha256=digest(changed),
        )
    with pytest.raises(ValueError):
        verify_prefix_pair(
            changed,
            changed,
            episode=assigned(),
            ll_sha256=digest(original),
            la_sha256=digest(original),
        )
    # A different legal action at initial overlap is mechanically possible.
    # Its identity is protected by independent episode pins and raw comparison.
    if change != "action":
        with pytest.raises(ValueError):
            verify_prefix_pair(
                changed,
                changed,
                episode=assigned(),
                ll_sha256=digest(changed),
                la_sha256=digest(changed),
            )


def joined_rollout(monkeypatch, ep, scenario, make_policy):
    """Use the actual F1B factory when joined, injecting only a manufactured Scenario."""
    from football_rl.research.final_env import make_env

    monkeypatch.setattr(Scenario, "from_id", classmethod(lambda cls, i, c: scenario))
    env = make_env(ep.version, assignment=lambda: ep)
    obs, reset = env.reset(seed=ep.physical_id, options={"scenario_id": ep.physical_id})
    actual = []
    policy = make_policy(ep.key("policy_action"))
    for _ in range(160):
        command = policy(obs)
        actual.append((obs.tobytes(), command.tobytes()))
        obs, reward, term, trunc, info = env.step(command)
        if term or trunc:
            return actual, info, terminal_witness(info, term, trunc)
    pytest.fail("Manufactured native episode exceeded its horizon")


@pytest.fixture
def joined():
    return pytest.importorskip(
        "football_rl.research.final_env",
        reason="requires R3's F1B factory in joint checkout",
    )


@pytest.mark.parametrize(
    "opponent",
    [
        "direct",
        "dribbling",
        "adaptive",
        "fixed_actual",
        "pressure_actual",
        "fixed_risk",
    ],
)
@pytest.mark.parametrize(
    "scenario",
    [
        Scenario(23.5, 0.0, 4.0, 20.0, 8.0, 0.3),  # current overlap
        Scenario(22.79, 0.0, 4.0, 20.0, 8.0, 0.3),  # release-frame contact
        Scenario(
            14.9, 1.0, 4.0, 20.0, 10.0, 0.3
        ),  # intervening possession and observed flight
    ],
)
def test_joined_raw_ll_la_prefix(joined, monkeypatch, opponent, scenario):
    ep = assigned(opponent)
    learned = lambda obs: LEARNED.copy()
    ll, il, wl = joined_rollout(monkeypatch, ep, scenario, lambda key: learned)
    la, ia, wa = joined_rollout(
        monkeypatch,
        ep,
        scenario,
        lambda key: hybrid(learned, fixed("rush", policy_key=key)),
    )

    def read(info):
        return canonical(info["final_terminal"]["raw_prefix"])

    assert (
        verify_prefix_pair(
            read(il), read(ia), episode=ep, ll_sha256=wl[1], la_sha256=wa[1]
        )
        == wl[1]
    )
    n = len(il["final_terminal"]["raw_prefix"]["rows"])
    assert ll[:n] == la[:n] and wl[2] == wa[2]
    if scenario.start_x in (23.5, 22.79):
        assert not wl[2]
    if not wl[2]:
        assert ll == la and wl == wa
        if scenario.start_x == 23.5:
            assert wl[0] == "interception" and il["final_terminal"]["release"] is None
        if scenario.start_x == 22.79:
            assert il["final_terminal"]["release"] is not None
    else:
        assert len(ll) > n and len(la) > n and ll[n][0] == la[n][0]
        assert ll[n][1] != la[n][1]
    if scenario.start_x == 14.9:
        assert wl[2]


@pytest.mark.parametrize(
    "detail,scenario",
    [
        ("pre_release_interception", Scenario(23.5, 0.0, 4.0, 20.0, 8.0, 0.3)),
        ("on_target_save", Scenario(22.79, 0.0, 4.0, 20.0, 8.0, 0.3)),
        ("off_target_contact", Scenario(22.79, 0.0, 4.0, 20.0, 8.0, 3.66)),
        ("natural_miss", Scenario(17.0, 5.0, 4.0, 20.0, 8.0, 5.0)),
        ("goal", Scenario(17.0, 5.0, 4.0, 20.0, 8.0, 3.3)),
        ("truncated", Scenario(10.0, 0.0, 0.0, 0.01, 8.0, 0.0)),
    ],
)
def test_actual_release_geometry_and_sparse_outcome(
    joined, monkeypatch, detail, scenario
):
    _, info, (outcome, prefix, flight) = joined_rollout(
        monkeypatch,
        assigned(),
        scenario,
        lambda key: fixed("stationary", policy_key=key),
    )
    trace = info["final_terminal"]
    assert trace["detail"] == detail and outcome == DETAIL[detail]
    assert info["base_reward"] == (
        -1 if outcome == "goal" else 0 if outcome == "truncated" else 1
    )
    if detail in ("on_target_save", "off_target_contact", "pre_release_interception"):
        assert not flight
    if detail == "off_target_contact":
        assert trace["release"]["realized_y"] == PITCH.goal_half_width
        assert trace["shot_fixed"]["outcome"] == "miss"
        wrong = deepcopy(info)
        wrong["final_terminal"]["detail"] = "on_target_save"
        with pytest.raises(ValueError):
            terminal_witness(wrong, True, False)
    if detail == "pre_release_interception":
        assert trace["release"] is trace["shot_fixed"] is trace["on_target"] is None
    if detail == "goal":
        wrong = deepcopy(info)
        wrong["final_terminal"]["terminal_row"]["event_fraction"] = 0.0
        with pytest.raises(ValueError):
            terminal_witness(wrong, True, False)


@pytest.mark.parametrize("name", ["stationary", "random", "greedy", "rush", "angle"])
@pytest.mark.parametrize("opponent", ["dribbling", "pressure_actual", "fixed_risk"])
def test_every_native_policy_on_actual_factory_frames(
    joined, monkeypatch, name, opponent
):
    ep = assigned(opponent)

    def reference(key):
        words = np.frombuffer(bytes.fromhex(key), dtype="<u4")
        if name == "random":
            return random_keeper(words[:4], words[4:])
        if name == "stationary":
            return stationary
        if name == "greedy":
            return greedy(PITCH)
        return positioning_keeper(PITCH, name)

    scenario = Scenario(14.9, 1.0, 4.0, 20.0, 10.0, 0.3)
    a, ia, wa = joined_rollout(monkeypatch, ep, scenario, reference)
    b, ib, wb = joined_rollout(
        monkeypatch, ep, scenario, lambda key: fixed(name, policy_key=key)
    )
    assert a == b and wa == wb
    assert canonical(ia["final_terminal"]) == canonical(ib["final_terminal"])


@pytest.mark.parametrize("target_y,expected", [(0.0, "goal"), (3.66, "save")])
def test_swept_goal_and_post_contact_ties(target_y, expected):
    from football_rl.research.final_controllers import _step

    velocity = np.array([0.4, 8.0])
    ball = np.array([PITCH.length, target_y]) - 0.025 * velocity
    keeper = np.array([24.5, target_y + np.sqrt(PITCH.reach**2 - 0.5**2)])
    env = FootballEnv()
    env.scenario_id = 3
    env.opponent_id = "direct"
    env.scenario = Scenario(14.0, 0.0, 4.0, 20.0, 10.0, target_y)
    env.steering = None
    env.state = State(
        ball.copy(),
        np.zeros(2),
        keeper,
        np.zeros(2),
        ball,
        velocity,
        shot=True,
        target_y=target_y,
    )

    def snapshot(state):
        return {
            k: v.tolist() if isinstance(v, np.ndarray) else v
            for k, v in vars(state).items()
        }

    row = dict(
        state=snapshot(env.state),
        observation=env._observation().tolist(),
        submitted_action=ZERO.tolist(),
    )
    obs, reward, term, trunc, info = env.step(ZERO)
    assert info["outcome"] == expected and info["event_fraction"] == pytest.approx(
        0.5, abs=1e-12
    )
    row.update(
        next_state=snapshot(env.state),
        next_observation=obs.tolist(),
        reward=reward,
        terminated=term,
        truncated=trunc,
        event_fraction=info["event_fraction"],
    )
    _step(row, assigned(), asdict(env.scenario), None, None, FootballEnv())
    row["next_state"]["outcome"] = "goal" if expected == "save" else "save"
    with pytest.raises(ValueError):
        _step(row, assigned(), asdict(env.scenario), None, None, FootballEnv())


def test_benchmark_terminal_callback_and_bound_ll_reuse(joined, monkeypatch):
    from football_rl.research.final_assessment import _record_assignment, assignment
    from football_rl.research.final_contract import Assessment

    scenario = Scenario(14.9, 1.0, 4.0, 20.0, 10.0, 0.3)
    monkeypatch.setattr(Scenario, "from_id", classmethod(lambda cls, i, c: scenario))
    actor = "ppo.0.A"
    binding = dict(
        panels={"iid": [2, 3]},
        streams={"iid": {"episode_shot": SHOT, "policy_action": POLICY}},
        policies={actor + "@102400": "a" * 64},
        environments={"v2": "b" * 64},
    )
    traces = []
    rows = []
    for stage in ("endpoint", "hybrid"):
        case = Assessment(stage, actor, 102400, "v2", "iid", 1)
        ep = assignment(case, binding)
        env = joined.make_env("v2", assignment=lambda: ep)

        def record(info, term, trunc):
            traces.append(canonical(info["final_terminal"]["raw_prefix"]))
            return terminal_witness(info, term, trunc)

        rows.append(
            _record_assignment(
                case,
                binding,
                env,
                lambda obs: LEARNED.copy(),
                rush=fixed("rush", policy_key=ep.key("policy_action")),
                terminal_witness=record,
            )
        )
    assert (
        verify_prefix_pair(
            *traces,
            episode=ep,
            ll_sha256=rows[0]["possession_prefix"],
            la_sha256=rows[1]["possession_prefix"],
        )
        == EXAMPLES["observed_flight"][2]
    )
    assert all(r["observed_flight"] for r in rows)


# Captured from the actual factory at 0e7392d. Three independently checkable
# cases fit in the source and reproduce identical raw archives on a clean join.
EXAMPLES = {
    "observed_flight": (
        "pressure_actual",
        Scenario(14.9, 1.0, 4.0, 20.0, 10.0, 0.3),
        "2eefde449025b7728830bf81ddf8d8ba6809be0158b166e2812a83348adfbc2a",
    ),
    "release_contact": (
        "fixed_actual",
        Scenario(22.79, 0.0, 4.0, 20.0, 8.0, 0.3),
        "dea5947b76beb4a2e5ab1da3fd3c4ca6fa82fa82eb46a2489c79613adcbb734c",
    ),
    "early_interception": (
        "direct",
        Scenario(23.5, 0.0, 4.0, 20.0, 8.0, 0.3),
        "88589563091cfae7fb687b78d422d161aaca7edec07ffba4bccb071d5618717a",
    ),
}


def manufacture_receipt(directory):
    """Write three manufactured LL/LA pairs only. Each canonical JSON file is hashed as stored."""
    from football_rl.research import controllers, final_controllers, final_env

    directory.mkdir(exist_ok=False)
    sources = {
        Path(module.__file__).name: digest(Path(module.__file__).read_bytes())
        for module in (controllers, final_controllers, final_env)
    }
    sources[Path(__file__).name] = digest(Path(__file__).read_bytes())
    receipt = dict(
        schema="football-f1b-r4-manufactured/v1",
        sources=sources,
        examples={},
        empirical_encounters=0,
        learning_updates=0,
    )
    for name, (opponent, scenario, pin) in EXAMPLES.items():
        ep = assigned(opponent)
        records = {}
        for arm in ("LL", "LA"):

            def make(key):
                def learned(_obs):
                    return LEARNED.copy()

                return (
                    learned
                    if arm == "LL"
                    else hybrid(learned, fixed("rush", policy_key=key))
                )

            with pytest.MonkeyPatch.context() as mp:
                calls, info, (outcome, computed, observed) = joined_rollout(
                    mp, ep, scenario, make
                )
            terminal = info["final_terminal"]
            assert computed == pin and terminal["observed_flight"] is observed
            prefix = f"{name}.{arm}.prefix.json"
            trace = f"{name}.{arm}.terminal.json"
            (directory / prefix).write_bytes(canonical(terminal["raw_prefix"]))
            (directory / trace).write_bytes(canonical(terminal))
            records[arm] = dict(
                prefix=prefix,
                prefix_sha256=pin,
                terminal=trace,
                terminal_sha256=digest((directory / trace).read_bytes()),
                outcome=outcome,
                observed_flight=observed,
                fixture_steps=len(calls),
            )
        verify_prefix_pair(
            *[(directory / records[a]["prefix"]).read_bytes() for a in ("LL", "LA")],
            episode=ep,
            ll_sha256=pin,
            la_sha256=pin,
        )
        receipt["examples"][name] = dict(episode=asdict(ep), arms=records)
    (directory / "receipt.json").write_bytes(canonical(receipt))
    return receipt


def test_manufactured_archive_readback(joined, tmp_path):
    out = tmp_path / "examples"
    r = manufacture_receipt(out)
    assert len(r["examples"]) == 3 and (out / "receipt.json").read_bytes() == canonical(
        r
    )
    for case in r["examples"].values():
        for arm in case["arms"].values():
            assert (
                digest((out / arm["terminal"]).read_bytes()) == arm["terminal_sha256"]
            )
            assert digest((out / arm["prefix"]).read_bytes()) == arm["prefix_sha256"]


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(
            "Usage: python tests/test_final_controllers.py NEW_FIXTURE_DIRECTORY"
        )
    manufacture_receipt(Path(sys.argv[1]))
