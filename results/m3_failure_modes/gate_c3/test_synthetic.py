"""Bounded mathematical and hand-authored fixtures. No research starts or fixture seeds."""

import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run
from run import np, torch
from analyze import analyze, bounds, opportunity, summarize
from football_rl.env import Scenario, State
from football_rl.opponents import Steering

MATH_SEED = 7482
MEASURED = {}


class ScriptedEnv(run.FootballEnv):
    def reset(self, *, seed, options):
        assert seed in (8, 9) and options == {"scenario_id": seed}
        self.scenario_id = seed
        self.opponent_id = self.fixed_opponent
        self.scenario = Scenario(22.6, 0.0, 4.0, 20.0, 0.5, 0.0)
        self.steering = None
        ball = np.array([22.6, 0.0])
        vel = np.array([4.0, 0.0])
        self.state = State(ball, vel, np.array([23.5, 0.0]), np.zeros(2), ball.copy(), vel.copy())
        return self._observation(), self._info()


class Fixtures(unittest.TestCase):
    def test_stationarity_and_coupling(self):
        n = 32768
        eta = np.random.default_rng(MATH_SEED).standard_normal((33, n, 2), dtype=np.float32)
        white = run.innovations(eta, 0.0)
        ar = run.innovations(eta, 0.9)
        np.testing.assert_array_equal(white, eta)
        np.testing.assert_array_equal(ar[0], white[0])
        np.testing.assert_allclose((ar[1:] - 0.9 * ar[:-1]) / np.sqrt(0.19), eta[1:], atol=2e-6)
        stats = {}
        for name, x, target in [("white", white, 0.0), ("ar1", ar, 0.9)]:
            for t in (0, 1, 8, 32):
                np.testing.assert_allclose(x[t].var(axis=0), 1.0, atol=0.035)
                np.testing.assert_allclose(x[t].mean(axis=0), 0.0, atol=0.025)
            variance = x.var(axis=1)
            for lag in (1, 4, 8):
                corr = float(np.corrcoef(x[:-lag].ravel(), x[lag:].ravel())[0, 1])
                self.assertLess(abs(corr - target**lag), 0.012)
                stats[f"{name}_lag{lag}"] = corr
            stats[name + "_fixed_time_variance_range"] = [
                float(variance.min()),
                float(variance.max()),
            ]
        MEASURED["gaussian_math"] = stats

    def test_reset_streams(self):
        args = (7, 11, 8, 2, 8)
        a = run.noise_path(*args)
        run.innovations(a, 0.9)
        np.testing.assert_array_equal(a, run.noise_path(*args))
        for key in [(7, 11, 9, 2, 8), (7, 11, 8, 3, 8), (7, 12, 8, 2, 8), (6, 11, 8, 2, 8)]:
            self.assertFalse(np.array_equal(a, run.noise_path(*key)))
        np.testing.assert_array_equal(run.innovations(a, 0.9)[:4], run.innovations(a[:4], 0.9))

    def test_native_sampling(self):
        env = ScriptedEnv()
        cfg = json.loads((run.ROOT / "configs/m3_official.json").read_bytes())["sac"]
        original = torch.get_rng_state()
        p = run.fixture(17, env, cfg)
        self.assertTrue(torch.equal(original, torch.get_rng_state()))
        old = run.fingerprint(p)
        for i in range(12):
            obs = np.linspace(-0.5, 0.5, 14, dtype=np.float32) * (i + 1) / 12
            with torch.random.fork_rng(devices=[]), torch.inference_mode():
                torch.manual_seed(720 + i)
                state = torch.get_rng_state()
                eps = torch.randn(1, 2).numpy()[0]
                custom, _ = run.action(p, obs, eps)
                torch.set_rng_state(state)
                native = p.predict(obs, deterministic=False)[0]
                np.testing.assert_array_equal(custom, native)
                np.testing.assert_array_equal(
                    run.bounded_action(custom), run.bounded_action(native)
                )
        self.assertEqual(old, run.fingerprint(p))
        self.assertFalse(any(x.requires_grad for x in p.parameters()))
        self.assertIsNone(p.actor.optimizer)
        MEASURED["native_submitted_actions_byte_equal"] = 12

    def test_partial_terminal_and_release(self):
        env = ScriptedEnv()
        env.reset(seed=8, options={"scenario_id": 8})
        with tempfile.TemporaryDirectory() as tmp:
            z = lambda obs, i: (np.zeros(2, np.float32), {})
            budget = dict(encounters=4, transitions=640, trace_bytes=200000)
            counts = dict(encounters=0, steps=0, trace_bytes=0)
            r, path, _ = run.play(env, 8, z, Path(tmp), (8, "rush"), counts, budget)
            self.assertEqual(r["outcome"], "interception")
            self.assertAlmostEqual(r["gap_m"], 0.7)
            rows = [
                json.loads(t) for t in (Path(tmp) / "8-rush.jsonl").read_text().splitlines()[1:]
            ]
            # Independently exercise a fractional contact inside a first motion interval.
            from dataclasses import replace

            env.state = replace(
                env.state,
                keeper=np.array([23.45, 0.0]),
                time=0.0,
                steps=0,
                outcome="ongoing",
                ball=np.array([22.6, 0.0]),
                attacker=np.array([22.6, 0.0]),
            )
            a = env.state
            _, _, term, _, info = env.step(np.zeros(2))
            self.assertTrue(term)
            self.assertAlmostEqual(info["event_fraction"], 0.75)
            run.check_geometry(a, env.state, env.config, a.keeper, 0.75, "interception")
            rows = rows[:1]
            rows[0].update(
                before=run.state(a),
                after=run.state(env.state),
                fraction=0.75,
                outcome="interception",
            )
            self.assertAlmostEqual(summarize(rows, env.config)[0]["pre_release_s"], 0.0375)
            self.assertTrue(opportunity(r, path)["rush"])
            rows[0]["fraction"] = 1
            with self.assertRaises(ValueError):
                summarize(rows, env.config)

    def test_release_interval_and_wall(self):
        # Synthetic linear trajectories deliberately approach closer during flight.
        a = dict(ball=[20.0, 0.0], keeper=[24.5, 0.0], keeper_v=[0.0, 0.0], time=0.0, shot=False)
        b = a | dict(ball=[20.2, 0.0], time=0.05)
        c = b | dict(ball=[21.2, 0.0], time=0.1, shot=True)
        d = c | dict(ball=[23.8, 0.0], time=0.125)
        rows = [
            dict(
                before=u,
                after=v,
                step=i + 1,
                outcome=o,
                fraction=f,
                effective=[0.0, 0.0],
                submitted=[0.0, 0.0],
            )
            for i, (u, v, o, f) in enumerate(
                [(a, b, "ongoing", 1.0), (b, c, "ongoing", 1.0), (c, d, "save", 0.5)]
            )
        ]
        r, path = summarize(rows, run.PitchConfig())
        self.assertAlmostEqual(r["gap_m"], 4.3)
        self.assertEqual(r["release_state"], b)
        self.assertEqual(r["wall_fraction"], 1.0)
        ref = opportunity(r, path)
        self.assertFalse(ref["rush"])
        self.assertEqual(ref["classification"], "impossible")
        self.assertAlmostEqual(bounds.swept(np.array([-1.0, 1.0]), np.array([2.0, 0.0]))[0], 1.0)

    def test_detect_mutation(self):
        cfg = json.loads((run.ROOT / "configs/m3_official.json").read_bytes())["sac"]
        envs = [ScriptedEnv(opponent=k) for k in ("direct", "dribbling")]
        p = run.fixture(17, envs[0], cfg)
        native = run.action

        def mutate(policy, obs, eps):
            next(policy.actor.parameters()).add_(1.0)
            return native(policy, obs, eps)

        reg = dict(
            physical_ids=[8, 9],
            fixture_seeds=[17],
            replicates=1,
            noise_master=7,
            rho=0.9,
            limits=dict(encounters=3, transitions=480, trace_bytes=100000),
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            torch.inference_mode(),
            patch.object(run, "action", mutate),
        ):
            with self.assertRaisesRegex(ValueError, "policy mutation"):
                run.run_plan(
                    Path(tmp), reg, envs, {17: p}, dict(encounters=0, steps=0, trace_bytes=0)
                )

    def test_terminal_crossing(self):
        env = ScriptedEnv()
        env.reset(seed=8, options={"scenario_id": 8})
        from dataclasses import replace

        ball = np.array([24.8, 0.0])
        env.state = replace(
            env.state,
            shot=True,
            ball=ball,
            ball_v=np.array([20.0, 0.0]),
            keeper=np.array([18.0, 0.0]),
            attacker_v=np.zeros(2),
            target_y=0.0,
        )
        old = env.state
        _, _, term, _, info = env.step(np.zeros(2))
        self.assertTrue(term)
        self.assertEqual(info["outcome"], "goal")
        self.assertAlmostEqual(info["event_fraction"], 0.2)
        run.check_geometry(old, env.state, env.config, old.keeper, 0.2, "goal")
        env.state = replace(old, ball=old.keeper.copy())
        old = env.state
        _, _, _, _, info = env.step(np.zeros(2))
        self.assertEqual(info["event_fraction"], 0.0)
        run.check_geometry(old, env.state, env.config, old.keeper, 0.0, "save")

    def test_pipeline_and_failures(self):
        reg = dict(
            physical_ids=[8, 10],
            fixture_seeds=[17, 18],
            replicates=2,
            rho=0.9,
            noise_master=7,
            bootstrap_seed=13,
            bootstrap_draws=200,
            limits=dict(encounters=18, transitions=2880, trace_bytes=1000000),
            screen=dict(
                min_gap_reduction_m=0.5,
                max_added_retreat_s=0.1,
                max_added_wall_fraction=0.02,
                max_prevention_loss=0.02,
            ),
        )
        envs = [ScriptedEnv(opponent=k) for k in ("direct", "dribbling")]
        cfg = json.loads((run.ROOT / "configs/m3_official.json").read_bytes())["sac"]
        policies = {s: run.fixture(s, envs[0], cfg) for s in reg["fixture_seeds"]}
        counts = dict(encounters=0, steps=0, trace_bytes=0)
        with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
            folder = Path(tmp)
            run.run_plan(folder, reg, envs, policies, counts)
            records = json.loads((folder / "encounters.json").read_bytes())
            self.assertEqual(len(list(folder.glob("*.jsonl"))), 18)
            self.assertEqual(counts["encounters"], 18)

            def trace(law):
                return [
                    json.loads(line)
                    for line in (folder / f"8-17-0-{law}.jsonl").read_text().splitlines()[1:]
                ]

            white, ar = trace("white"), trace("ar1")
            for a, b in zip(white, ar):
                np.testing.assert_array_equal(a["eta"], b["eta"])
            np.testing.assert_array_equal(white[0]["submitted"], ar[0]["submitted"])
            for rows, rho in [(white, 0.0), (ar, 0.9)]:
                eta = np.array([r["eta"] for r in rows], np.float32)
                np.testing.assert_array_equal(
                    run.innovations(eta, rho), [r["epsilon"] for r in rows]
                )
            bad_trace = [dict(r) for r in white]
            bad_trace[-1]["step"] += 1
            with self.assertRaises(ValueError):
                summarize(bad_trace, envs[0].config)

            def summary(rows):
                return analyze(rows, [8, 9], [17, 18], 2, reg, draws=200)

            for bad in [records[:-1], records + [records[0]]]:
                with self.assertRaises(ValueError):
                    summary(bad)
            # Known clustered effects independent of simulation: unequal fixtures,
            # matched replications and one start per stratum yield an exact interval.
            for r in records:
                r["gap_m"] = 4 - (r["law"] == "ar1") * (1 if r["seed"] == 17 else 2)
                for m in ("retreat_s", "wall_fraction", "prevention"):
                    r[m] = 0
            result = summary(records)
            np.testing.assert_equal(result["contrasts"]["gap_m"]["pooled"]["ci95"], [-1.5, -1.5])
            self.assertTrue(result["screen_pass"])
            four_starts = [dict(r) for r in records] + [r | {"sid": r["sid"] + 2} for r in records]
            for r in four_starts:
                r["gap_m"] = 4.0 if r["law"] == "ar1" and r["sid"] == 10 else 0.0
            clustered = analyze(four_starts, [8, 9, 10, 11], [17, 18], 2, reg, draws=1000)
            self.assertEqual(
                clustered["contrasts"]["gap_m"]["pooled"], dict(delta=1.0, ci95=[0.0, 2.0])
            )
            for index, metric, gate, value in [
                (1, "retreat_s", "retreat", 8.0),
                (1, "wall_fraction", "wall", 0.4),
                (0, "prevention", "prevention", 1),
            ]:
                records[index][metric] = value
                failed = summary(records)
                self.assertFalse(failed["screen_pass"])
                self.assertEqual(
                    [k for k, v in failed["screen_components"].items() if not v], [gate]
                )
                records[index][metric] = 0
            with self.assertRaises(ValueError):
                run.play(envs[0], 8, None, folder, ("bad",), counts, reg["limits"])
            MEASURED["scripted_pipeline"] = counts


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    t = time.monotonic()
    with (
        patch.object(run.FootballEnv, "reset", side_effect=AssertionError("empirical reset")),
        patch.object(Scenario, "from_id", side_effect=AssertionError("scenario sampling")),
        patch.object(Steering, "sample", side_effect=AssertionError("steering sampling")),
    ):
        result = unittest.TextTestRunner(verbosity=2).run(
            unittest.defaultTestLoader.loadTestsFromTestCase(Fixtures)
        )
    print(
        json.dumps(
            dict(
                tests=result.testsRun,
                passed=result.wasSuccessful(),
                seconds=time.monotonic() - t,
                empirical_encounters=0,
                learning_updates=0,
                measurements=MEASURED,
            ),
            indent=2,
        )
    )
    sys.exit(not result.wasSuccessful())
