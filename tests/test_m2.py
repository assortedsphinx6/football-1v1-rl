from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import gymnasium as gym
from gymnasium.utils.env_checker import check_env as gym_check
import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env as sb3_check

from football_rl import FootballEnv, PitchConfig
from football_rl.env import bounded_action, project_motion
from football_rl.evaluation import flight_action, greedy, positioning_keeper
from football_rl.opponents import BANKS, Steering, adaptive_target, bank_opponent


ROOT = Path(__file__).resolve().parents[1]
M1 = json.loads((ROOT / "results/m1_smoke.json").read_text())


@pytest.mark.parametrize(
    ("sid", "steps", "outcome", "digest"),
    [
        (
            1000,
            34,
            "save",
            "4aa902d22b312322e77e19156a091b22ddd5ebfe7bd5a526f79ff3315e594b23",
        ),
        (
            1001,
            46,
            "interception",
            "fe086ef3c8a542369242eca33510ee04cd2a0b78ac831b6b24a0a9289c2ad2fd",
        ),
        (
            1005,
            28,
            "goal",
            "f0636bf745b02ad51ac35d530effacca259f230565482a06319c64aa80caee0d",
        ),
    ],
)
def test_m1_golden_trajectory(sid, steps, outcome, digest):
    # Generated against the accepted 210347f implementation. Quantize normalized
    # coordinates at 1e-5 to allow platform-level floating point roundoff.
    env = FootballEnv(PitchConfig(**M1["pitch"]))
    obs, _ = env.reset(options={"scenario_id": sid})
    trace = [obs]
    policy = greedy(env.config)
    while env.state.outcome == "ongoing":
        obs = env.step(policy(obs))[0]
        trace.append(obs)
    encoded = np.rint(np.asarray(trace, dtype=float) * 1e5).astype("<i4").tobytes()
    assert (env.state.steps, env.state.outcome, sha256(encoded).hexdigest()) == (
        steps,
        outcome,
        digest,
    )


def test_split_contract_and_rng_streams():
    past = [*M1["train_scenario_ids"], *range(1000, 1064), *range(10000, 10128)]
    banks = sorted(BANKS.values(), key=lambda r: r.start)
    assert all(left.stop <= right.start for left, right in zip(banks, banks[1:]))
    assert all(sid not in bank for sid in past for bank in banks)
    for name in ("train", "development", "final_id"):
        ids = BANKS[name]
        assert len(ids) % 2 == 0 and {bank_opponent(name, i) for i in ids[:2]} == {
            "direct",
            "dribbling",
        }
    assert bank_opponent("held_out", BANKS["held_out"].start) == "adaptive"
    with pytest.raises(ValueError):
        FootballEnv(bank="train", opponent="adaptive")
    env = FootballEnv(bank="train")
    for name in ("development", "final_id", "held_out"):
        with pytest.raises(ValueError):
            env.reset(options={"scenario_id": BANKS[name].start})
    twin = FootballEnv(bank="train")
    for n in range(20):
        seed = 81 if n == 0 else None
        obs, info = env.reset(seed=seed)
        other, info2 = twin.reset(seed=seed)
        np.testing.assert_array_equal(obs, other)
        assert (
            info == info2
            and env.scenario == twin.scenario
            and env.steering == twin.steering
        )
        assert info["opponent_id"] in ("direct", "dribbling")
        env.step([0, 1])  # policy and episode duration do not advance scenario RNG


def test_m2_checkers():
    gym_check(gym.make("Football1v1-v0", bank="development").unwrapped)
    sb3_check(FootballEnv(bank="train"), warn=True)


@pytest.mark.parametrize("deadline", [0.15, 5.0])
def test_dribble_motion_single_release_and_flight(deadline):
    c = PitchConfig(dribble_deadline=deadline)
    env = FootballEnv(c, opponent="dribbling", contact_enabled=False)
    for sid in range(16):
        env.reset(options={"scenario_id": sid})
        releases = 0
        while env.state.outcome == "ongoing":
            old = env.state
            eligible = (
                c.length - old.ball[0] <= env.scenario.release_distance
                or old.time >= deadline
            )
            obs, _, _, trunc, info = env.step([0, 0])
            s = env.state
            assert env.observation_space.contains(obs) and not trunc
            assert s.shot == (old.shot or eligible)
            if s.shot:
                releases += int(not old.shot)
                np.testing.assert_array_equal(s.attacker, old.attacker)
                assert s.ball_v[0] > 0 and np.linalg.norm(s.ball_v) == pytest.approx(
                    env.scenario.shot_speed
                )
                if old.shot:
                    np.testing.assert_array_equal(s.ball_v, old.ball_v)
            else:
                assert (
                    s.attacker[0] > old.attacker[0]
                    and abs(s.attacker[1]) <= c.half_width
                )
                assert (
                    np.linalg.norm(s.attacker_v) <= env.scenario.dribble_speed + 1e-12
                )
                np.testing.assert_array_equal(s.ball, s.attacker)
                np.testing.assert_allclose(
                    s.ball - old.ball, c.dt * s.attacker_v, atol=1e-12
                )
        assert releases == 1 and info["outcome"] == "goal"


@pytest.mark.parametrize("sign", [-1, 1])
def test_outward_steering_at_touchline(sign):
    c = PitchConfig()
    steering = Steering(0.75, 0.5, sign * np.pi / 2)
    for margin in (0, 1e-4, 0.05):
        y = sign * (c.half_width - margin)
        v = steering.velocity(0, y, 6, c.half_width, c.dt)
        assert 0 < v[0] and np.linalg.norm(v) <= 6
        assert abs(y + c.dt * v[1]) <= c.half_width
        if margin:
            assert abs(y + c.dt * v[1]) < c.half_width


def test_sampled_steering_turns_and_remains_hidden():
    a = FootballEnv(opponent="dribbling")
    obs, _ = a.reset(options={"scenario_id": 134})
    s = a.steering
    assert s == Steering.sample(134) and s != Steering.sample(135)
    assert (
        0.35 <= s.amplitude <= 0.75
        and 0.45 <= s.frequency <= 0.85
        and 0 <= s.phase < 2 * np.pi
    )
    signs = {np.sign(s.velocity(t, 0, 4, 12, 0.05)[1]) for t in np.arange(0, 3, 0.05)}
    assert {-1, 1} <= signs
    actions = [positioning_keeper(a.config, k)(obs) for k in ("angle", "rush")]
    a.steering = Steering.sample(135)
    a.scenario = replace(a.scenario, release_distance=8.0, shot_speed=25, target_y=3.3)
    np.testing.assert_array_equal(a._observation(), obs)
    for style, action in zip(("angle", "rush"), actions):
        np.testing.assert_array_equal(
            positioning_keeper(a.config, style)(a._observation()), action
        )


@pytest.mark.parametrize(
    "keeper_y,draw,expected",
    [(2.0, 1, -3.4), (-2.0, -1, 3.4), (0, -1, -3.4), (0, 1, 3.4)],
)
def test_adaptive_clearance_and_release_uses_prestep_geometry(keeper_y, draw, expected):
    # Construct one analytical release, outside every M2 experiment bank.
    env = FootballEnv(opponent="adaptive", contact_enabled=False)
    env.reset(options={"scenario_id": 42})
    b = np.array([16.0, 0.0])
    k = np.array([23.0, keeper_y])
    assert adaptive_target(b, k, env.config, draw) == expected
    env.scenario = replace(env.scenario, release_distance=10.0, target_y=draw)
    env.state = replace(env.state, ball=b, attacker=b.copy(), keeper=k)
    obs = env._observation()
    env.step([0, 1])
    assert not obs[12] and env.state.shot and env.state.target_y == expected
    np.testing.assert_array_equal(env.state.attacker, b)
    direction = np.array([9.0, expected])
    np.testing.assert_allclose(
        env.state.ball_v,
        env.scenario.shot_speed * direction / np.linalg.norm(direction),
    )
    assert env.state.ball[0] > b[0]


@pytest.mark.parametrize("style", ["rush", "angle"])
def test_keepers_use_shared_actuator_and_finish(style):
    env = FootballEnv(bank="development")
    c = env.config
    p = positioning_keeper(c, style)
    for sid in BANKS["development"][:8]:
        obs, _ = env.reset(options={"scenario_id": sid})
        while env.state.outcome == "ongoing":
            action = p(obs)
            assert (
                env.action_space.contains(action) and np.linalg.norm(action) <= 1 + 1e-7
            )
            old = env.state
            end, v = project_motion(
                old.keeper, old.keeper_v, bounded_action(action), c, c.dt
            )
            obs, *_, info = env.step(action)
            assert env.observation_space.contains(obs)
            if env.state.outcome == "ongoing":
                np.testing.assert_allclose(env.state.keeper, end, atol=1e-12)
                np.testing.assert_allclose(env.state.keeper_v, v, atol=1e-12)
        assert info["outcome"] in ("save", "goal", "interception")


def test_positioning_and_reachable_shot_fixture():
    c = PitchConfig()
    env = FootballEnv(c)
    obs, _ = env.reset(seed=43)
    obs[8:10] = [10 / c.length, 0]
    obs[9:12] = [0, 0.2, 0]
    obs[4:6] = [18 / c.length, 0]
    assert (
        positioning_keeper(c, "rush")(obs)[0]
        < 0
        < positioning_keeper(c, "angle")(obs)[0]
    )
    # The keeper can close a 1 m lateral gap during the approaching ball's flight.
    ball = np.array([17.0, 1.0])
    ball_v = np.array([15.0, 0.0])
    keeper = np.array([23.0, 0.0])
    keeper_v = np.zeros(2)
    env.state = replace(
        env.state, shot=True, ball=ball, ball_v=ball_v, keeper=keeper, keeper_v=keeper_v
    )
    cmd = flight_action(ball, ball_v, keeper, keeper_v, c)
    while env.state.outcome == "ongoing":
        env.step(cmd)
    assert env.state.outcome == "save"
