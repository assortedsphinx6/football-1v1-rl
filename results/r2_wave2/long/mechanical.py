"""Synthetic lifecycle and readback witnesses. No physical resets, environment steps or fitting."""

import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runner as run
import readback as rb
import numpy as np
import torch


def native_roundtrip(out):
    plan = run.PLAN
    cfg = run.checked_config(run.ROOT)
    pitch = run.PitchConfig(**cfg["pitch"])
    obs = np.linspace(-1, 1, 14 * 11, dtype=np.float32).reshape(11, 14)
    hashes = {}
    for pair, algo in run.cells(plan):
        env = run.Stream(
            pitch,
            pair,
            plan["candidate_ids_half_open"]["synthetic_only"],
            0,
            io.StringIO(),
            io.BytesIO(),
        )
        with (
            patch.object(
                run.FootballEnv, "reset", side_effect=AssertionError("real reset")
            ),
            patch.object(
                run.FootballEnv, "step", side_effect=AssertionError("real step")
            ),
        ):
            m = run.construct(cfg, algo, env, pair)
            origin = run.learner_state(m)
            assert hashes.setdefault((pair["init"], algo), origin) == origin
            assert run.counts(m, algo) == dict.fromkeys(run.counts(m, algo), 0)
            pre = run.rng_state(m)
            path = out / f"probe-{pair['pair']}-{algo}.zip"
            m.save(path)
            restored = run.load_checkpoint(run.MODELS[algo], path, "cpu")
            run.verify_model(restored, cfg, algo, pair["init"], 0)
            assert run.learner_state(restored) == origin
            np.testing.assert_array_equal(
                m.predict(obs, deterministic=True)[0],
                restored.predict(obs, deterministic=True)[0],
            )
            assert run.rng_state(m) == pre and env.total == env.started == 0
    return len(set(hashes.values()))


def emit(path, pair, algo, plan):
    path.mkdir()
    banks = plan["candidate_ids_half_open"]
    n = plan["budget"]["training_steps_per_cell"]
    seq = np.random.default_rng(pair["resets"])
    with (path / "episodes.jsonl").open("w") as f:
        at = 0
        while True:
            sid = int(seq.integers(*banks["train"]))
            f.write(json.dumps(["reset", at, sid]) + "\n")
            if at == n:
                break
            at += 160
            f.write(json.dumps(["end", at, sid, 160, "goal"]) + "\n")
    with (path / "training_actions.f32").open("wb") as f:
        f.truncate(8 * n)
    rows = []
    for step in plan["budget"]["checkpoint_steps"]:
        ck = path / f"model-{step}.zip"
        ck.write_bytes(f"fabricated {algo} {pair['init']} {step}".encode())
        updates = max(0, step - 512)
        c = (
            {"actor_value": step * 10 // 256}
            if algo == "ppo"
            else dict.fromkeys(("actor", "twin_critic", "temperature"), updates)
        )
        run.write(
            path / f"state-{step}.json",
            dict(
                algo=algo,
                step=step,
                pair=pair["pair"],
                checkpoint_sha256=rb.sha(ck),
                learner_sha256=rb.sha(ck),
                optimizer=c,
                seconds=0,
                replay_draws=c.get("actor", 0) * 64,
                ppo_read_rows=step * 10 if algo == "ppo" else None,
                started=step // 160 + 1,
                partial_steps=0,
            ),
        )
        for bank in (
            ("diagnostic", "fresh_iid", "fresh_adaptive")
            if step in (204800, 409600)
            else ("diagnostic",)
        ):
            for sid in range(*banks[bank]):
                win = algo == "sac" and step == 409600 and sid % 2 == 0
                rows.append(
                    [
                        step,
                        bank,
                        sid,
                        (
                            "adaptive"
                            if bank == "fresh_adaptive"
                            else ("direct", "dribbling")[sid % 2]
                        ),
                        1,
                        "interception" if win else "goal",
                    ]
                )
    with (path / "assessment.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    with (path / "assessment_actions.f32").open("wb") as f:
        f.truncate(len(rows) * 8)
    run.write(path / "eval-clock.json", dict(seconds=0))


def main():
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        r = native_roundtrip(out)
        assert r == 4, "two algorithms x two initializations"
        for pair, algo in run.cells(run.PLAN):
            emit(out / f"pair-{pair['pair']}-{algo}", pair, algo, run.PLAN)
        result = rb.reconcile(out, run.PLAN)
        assert result["totals"] == dict(
            training_steps=3276800,
            assessment_steps=8800,
            assessment_encounters=8800,
            actor_value=64000,
            actor=1636352,
            twin_critic=1636352,
            temperature=1636352,
        )
        assert result["primary"] == dict(pair="equal_mean", pp=50.0, lo=50.0, hi=50.0)
        f = out / "pair-1-ppo/assessment.jsonl"
        with f.open("a") as extra:
            extra.write(f.read_text().splitlines()[0] + "\n")
        try:
            rb.reconcile(out, run.PLAN)
        except ValueError as e:
            assert "duplicate" in str(e)
        else:
            raise AssertionError("duplicated start accepted")
        try:
            run.require_protected_window()
        except ValueError as e:
            assert "requires R6" in str(e)
        else:
            raise AssertionError("unreleased entry accepted")
    print(
        json.dumps(
            dict(
                native_zero_step_checkpoints=8,
                distinct_native_initial_models=4,
                deterministic_action_comparisons=88,
                physical_resets=0,
                actual_interactions=0,
                optimizer_updates=0,
                synthetic_cells=8,
                manufactured_assessment_rows=8800,
                duplicate_rejected=True,
                unreleased_entry_rejected=True,
                synthetic_result=result["primary"],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
