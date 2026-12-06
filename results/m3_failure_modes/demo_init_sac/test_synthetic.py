"""Handwritten data and artificial Gym transitions only. No native online optimizer step."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run
from analysis import cell_report, decision, STEPS
import gymnasium as gym
import numpy as np
import torch


class Toy(gym.Env):
    def __init__(self, *args, opponent="direct"):
        self.fixed_opponent = opponent
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (14,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
        self.n = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.n = 0
        self.sid = (options or {}).get("scenario_id", 0)
        return np.zeros(14, np.float32), dict(
            scenario_id=self.sid, opponent_id=self.fixed_opponent
        )

    def step(self, action):
        self.n += 1
        terminal = self.n == 8
        return (
            np.full(14, 0.25, np.float32),
            float(terminal),
            terminal,
            False,
            dict(
                scenario_id=self.sid,
                opponent_id=self.fixed_opponent,
                outcome="save" if terminal else "ongoing",
                steps=self.n,
            ),
        )


class Checks(unittest.TestCase):
    def test_selection(self):
        arrays = dict(
            split=np.array([0, 0, 1, 0]),
            behavior=np.array([0, 1, 0, 2]),
            obs=np.arange(56, dtype=np.float32).reshape(4, 14),
            action=np.ones((4, 2), np.float32),
        )
        obs, act = run.select_demos(arrays)
        np.testing.assert_array_equal(obs, arrays["obs"][:2])
        self.assertEqual(len(act), 2)

    def test_native_match_boundary_and_frozen_eval(self):
        cfg = run.read(run.CONFIG)
        checkpoints = []
        for intervention in (False, True):
            model = run.SAC("MlpPolicy", Toy(), seed=19, device="cpu", **cfg["sac"])
            initial = run.learner_state(model)
            fixed = (
                list(model.critic.parameters())
                + list(model.critic_target.parameters())
                + [model.log_ent_coef]
            )
            h = run.digest_tensors(fixed)
            rng = run.rng_state(model)
            if intervention:
                obs = torch.ones((8, 14), dtype=torch.float32)
                actions = torch.tensor([[1.0, -1.0]] * 8)
                with torch.no_grad():
                    before = model.actor(obs, deterministic=True).clone()
                cost = run.fit(model.actor, obs, actions, 91, updates=3, batch=4)
                self.assertEqual(cost["rows_drawn"], 12)
                self.assertFalse(
                    torch.equal(before, model.actor(obs, deterministic=True))
                )
            self.assertEqual(run.digest_tensors(fixed), h)
            self.assertEqual(run.rng_state(model), rng)
            self.assertEqual(run.optimizers(model, 0), 0)
            self.assertEqual(model.replay_buffer.pos, 0)
            # Native collection on artificial data through warm-up only. Guard train explicitly.
            with patch.object(
                model, "train", side_effect=AssertionError("online optimizer forbidden")
            ):
                model.learn(512, reset_num_timesteps=False)
            checkpoints.append((initial, run.warm_hash(model)))
            self.assertEqual(run.optimizers(model, 512), 0)
            with torch.enable_grad():
                model.actor.action_log_prob(torch.ones((2, 14)))
            rng = run.rng_state(model)
            policy = run.frozen_actor(model)
            np.testing.assert_array_equal(
                policy.predict(np.zeros(14, np.float32), deterministic=True)[0],
                model.predict(np.zeros(14, np.float32), deterministic=True)[0],
            )
            with (
                tempfile.TemporaryDirectory() as d,
                patch.object(run, "FootballEnv", Toy),
            ):
                rows = run.evaluate(policy, None, [20, 22], True, Path(d) / "toy.jsonl")
                self.assertEqual(rows, [[20, 8, "save"], [21, 8, "save"]])
            self.assertEqual(rng, run.rng_state(model))
        self.assertEqual(checkpoints[0], checkpoints[1])

    def test_cell_entry_and_warmup_barrier(self):
        class UntilWarmup(Exception):
            pass

        class ToyTraining(Toy):
            def __init__(self, pitch, stream, bank, log):
                super().__init__()
                self.stream = np.random.default_rng(stream)
                self.total = 0
                self.outcomes = {}
                self.first = None

            def step(self, action):
                self.total += 1
                return super().step(action)

        original_witness = run.paired_witness
        original_fit = run.fit

        def witness(folder, arm, name, value):
            original_witness(folder, arm, name, value)
            if name == "warmup":
                raise UntilWarmup

        cfg = run.read(run.CONFIG)
        pair = dict(seed=27, reset=28, supervised=29)
        banks = dict(train=[30, 40], diagnostic=[40, 42])
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(run, "TrainingEnv", ToyTraining),
            patch.object(run, "FootballEnv", Toy),
            patch.object(run, "paired_witness", witness),
            patch.object(run, "fit", lambda a, o, t, s: original_fit(a, o, t, s, 2, 4)),
            patch.object(
                run.SAC, "train", side_effect=AssertionError("no online updates")
            ),
        ):
            for arm in ("control", "demo"):
                with self.assertRaises(UntilWarmup):
                    run.cell(
                        Path(tmp) / arm,
                        arm,
                        pair,
                        banks,
                        cfg,
                        (torch.ones(8, 14), torch.ones(8, 2)),
                    )
                self.assertTrue((Path(tmp) / arm / "checkpoint-0.json").exists())

    def test_paired_intervals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pairs = [{"seed": i} for i in (3, 5, 7)]
            for p in pairs:
                for arm in run.ARMS:
                    folder = root / str(p["seed"]) / arm
                    folder.mkdir(parents=True)
                    rows = [
                        [i, 1, "interception" if arm == "demo" else "goal"]
                        for i in range(100)
                    ]
                    (folder / f"{STEPS[-1]}-fresh.jsonl").write_text(
                        "".join(json.dumps(x) + "\n" for x in rows)
                    )
            ci = run.fresh_intervals(root, pairs, [0, 100])
            self.assertEqual(ci["pooled"]["interception"], [100.0, 100.0])
            self.assertEqual(ci["5"]["prevention"], [100.0, 100.0])

    def test_metrics(self):
        banks = {
            b: [k, k + 100]
            for b, k in [("diagnostic", 0), ("fresh", 200), ("adaptive", 400)]
        }

        def report(n):
            ledger = {}
            for bank, (a, b) in banks.items():
                for step in (STEPS if bank == "diagnostic" else (STEPS[-1],)):
                    count = n if step == 0 or bank != "diagnostic" else 0
                    ledger[bank, step] = [
                        [sid, 1, "interception" if sid < a + count else "goal"]
                        for sid in range(a, b)
                    ]
            return cell_report(ledger, banks)

        c, d = report(0), report(5)
        self.assertIsNone(c["retention"][-1]["fraction"])
        self.assertEqual(d["retention"][-1]["lost"], 5)
        self.assertAlmostEqual(d["normalized_auc"]["interception"], 0.25)
        pairs = {s: dict(control=c, demo=d) for s in range(3)}
        self.assertTrue(decision(pairs)["pass_screen"])
        harm = report(5)
        safer_control = report(0)
        safer_control["terminal"]["fresh"]["prevention"] = 8
        self.assertFalse(
            decision({s: dict(control=safer_control, demo=harm) for s in range(3)})[
                "pass_screen"
            ]
        )
        pairs[1] = dict(control=c, demo=report(4))
        self.assertFalse(decision(pairs)["pass_screen"])
        with self.assertRaises(ValueError):
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                for arm, value in [("control", 1), ("demo", 2)]:
                    folder = root / arm
                    folder.mkdir()
                    run.paired_witness(folder, arm, "toy", value)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
