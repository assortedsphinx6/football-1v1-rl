"""Inference-only scale manipulation with common physical starts and Gaussian innovations."""

import gzip
import hashlib
import json
import numpy as np
import torch

from policies import action, append, prefit_panel, weights, write
from football_rl.env import FootballEnv
import r1_bounds as bounds


def possession_frame(s):
    return [s.time, *s.ball.tolist(), *s.keeper.tolist(), *s.keeper_v.tolist()]


def episode(env, obs, policy, noise, scale):
    path = [env.state.ball.tolist()]
    frames = [possession_frame(env.state)]
    pre_time = accel = alignment = wall = run = longest = approach = 0.0
    nearest = float(np.linalg.norm(env.state.ball - env.state.keeper))
    reached_release = False
    for i in range(160):
        before = env.state
        cmd, _ = action(policy, obs, None if scale == 0 else noise[i], scale)
        obs, reward, terminal, trunc, info = env.step(cmd)
        s = env.state
        if not before.shot and s.shot:
            reached_release = True
        if not s.shot:
            path.append(s.ball.tolist())
            frames.append(possession_frame(s))
            dt = s.time - before.time
            rel = before.ball - before.keeper
            delta = s.keeper - before.keeper
            db = s.ball - before.ball - delta
            q = np.clip(-float(rel @ db) / max(float(db @ db), 1e-30), 0.0, 1.0)
            nearest = min(nearest, float(np.linalg.norm(rel + q * db)))
            if dt > 0:
                v = delta / dt
                closing = float(v @ rel) / max(np.linalg.norm(rel), 1e-30)
                run = run + dt if closing >= 1.0 else 0.0
                longest = max(longest, run)
                approach += max(0.0, closing) * dt
                alignment += dt * closing / max(np.linalg.norm(v), 1e-30)
                accel += np.linalg.norm(s.keeper_v - before.keeper_v)
                wall += dt * int(
                    np.any(
                        np.isclose(s.keeper, bounds.LOW, atol=1e-8, rtol=0)
                        | np.isclose(s.keeper, bounds.HIGH, atol=1e-8, rtol=0)
                    )
                )
                pre_time += dt
        if terminal or trunc:
            assert terminal and not trunc and info["steps"] == i + 1
            d = max(pre_time, 1e-30)
            return (
                dict(
                    steps=i + 1,
                    outcome=s.outcome,
                    pre_seconds=pre_time,
                    pursuit_seconds=longest,
                    approach_m_s=approach / d,
                    acceleration_m_s2=accel / d,
                    velocity_alignment=alignment / d,
                    wall_fraction=wall / d,
                    min_separation_m=nearest,
                    interception=int(s.outcome == "interception"),
                    prevention=int(s.outcome != "goal"),
                ),
                (path if reached_release else None),
                frames,
            )
    raise AssertionError("Episode horizon")


@torch.inference_mode()
def run(out, config):
    out.mkdir(parents=True, exist_ok=False)
    panel = prefit_panel(config)
    before = {k: weights(a) for k, a in panel.items()}
    start, stop = config["physical_ids"]["balanced"]
    root_noise = config["rng_domains"]["innovations"][0]
    counters = {s: dict(eval_resets=0, eval_steps=0) for s in panel}
    with (
        (out / "episodes.jsonl").open("x") as f,
        (out / "opportunities.jsonl").open("x") as op,
        gzip.open(out / "possession.jsonl.gz", "xt", compresslevel=3) as trace,
    ):
        for idx, sid in enumerate(range(start, stop)):
            opp = ("direct", "dribbling")[idx % 2]
            certificate = None
            nintercept = 0
            for seed, actor in panel.items():
                for mode, reps, scale in [
                    ("mean", 1, 0.0),
                    ("native", 3, 1.0),
                    ("half", 3, 0.5),
                ]:
                    for rep in range(reps):
                        noise = (
                            np.random.default_rng([root_noise + idx, rep])
                            .standard_normal((160, 2))
                            .astype("<f4")
                        )
                        env = FootballEnv(opponent=opp)
                        obs, info = env.reset(seed=sid, options={"scenario_id": sid})
                        assert info["scenario_id"] == sid and info["opponent_id"] == opp
                        row, path, frames = episode(env, obs, actor, noise, scale)
                        append(
                            trace,
                            dict(
                                sid=sid,
                                seed=seed,
                                mode=mode,
                                rep=rep,
                                released=path is not None,
                                terminal_outcome=env.state.outcome,
                                steps=env.state.steps,
                                frames=frames,
                            ),
                        )
                        append(
                            f,
                            dict(
                                sid=sid,
                                opponent=opp,
                                seed=seed,
                                mode=mode,
                                rep=rep,
                                noise_sha256=(
                                    hashlib.sha256(noise.tobytes()).hexdigest()
                                    if scale
                                    else None
                                ),
                                **row,
                            ),
                        )
                        counters[seed]["eval_steps"] += row["steps"]
                        counters[seed]["eval_resets"] += 1
                        nintercept += row["interception"]
                        if path and certificate is None:
                            lo, hi, *_ = bounds.possession(path)
                            certificate = dict(
                                lower=lo, upper=hi, status=bounds.status(lo, hi)
                            )
            if certificate is None:
                assert nintercept == 21
                certificate = dict(lower=None, upper=None, status="all-intercepted")
            append(op, dict(sid=sid, opponent=opp, **certificate))
    assert before == {k: weights(a) for k, a in panel.items()}
    assert all(
        c["eval_resets"] == 448 and c["eval_steps"] <= 71680 for c in counters.values()
    )
    write(
        out / "complete.json",
        dict(
            per_cell=counters,
            weights=before,
            updates=0,
            possession_sha256=hashlib.sha256(
                (out / "possession.jsonl.gz").read_bytes()
            ).hexdigest(),
        ),
    )
