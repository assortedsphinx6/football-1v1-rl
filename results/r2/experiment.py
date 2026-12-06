"""Registered R2a worker using the frozen demonstration-fitting and native SAC paths."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREP = ROOT / "results/m3_failure_modes/demo_init_sac"
sys.path[:0] = [str(PREP), str(HERE)]
import run as parent
import numpy as np
import torch
from evidence import read, require, save, sha
from analysis import STEPS, cell_report, scores
from native import attach

ART = ROOT / "artifacts/r2a-retention-v1"
REG = HERE / "registration.json"
ARMS = ("ordinary", "freeze")


def verify(seal):
    require(sha(REG) == seal, "R2 registration")
    reg = read(REG)
    for name, digest in reg["files"].items():
        require(sha(ROOT / name) == digest, name)
    return reg, parent.verify_inputs(reg["parent_seal"])


def evaluate(model, bank, limits, folder, step, actor, pitch):
    envs = [
        parent.FootballEnv(pitch, opponent=o)
        for o in (
            ("adaptive", "adaptive") if bank == "adaptive" else ("direct", "dribbling")
        )
    ]
    rows = []
    with (folder / f"{step}-{bank}.jsonl").open("x") as log, torch.inference_mode():
        for sid in range(*limits):
            env = envs[sid % 2]
            obs, info = env.reset(seed=sid, options={"scenario_id": sid})
            require(
                info["scenario_id"] == sid
                and info["opponent_id"] == env.fixed_opponent,
                "scenario binding",
            )
            seconds = closing = wall = 0.0
            for n in range(1, 161):
                s = env.state
                obs, _, terminal, trunc, info = env.step(
                    actor.predict(obs, deterministic=True)[0]
                )
                require(not trunc, "diagnostic truncation")
                after = env.state
                if not after.shot:
                    dt = after.time - s.time
                    to_ball = s.ball - s.keeper
                    closing += float((after.keeper - s.keeper) @ to_ball) / max(
                        1e-12, float(np.linalg.norm(to_ball))
                    )
                    seconds += dt
                    if (
                        min(
                            after.keeper[0] - pitch.keeper_x_bounds[0],
                            pitch.keeper_x_bounds[1] - after.keeper[0],
                            pitch.half_width - abs(after.keeper[1]),
                        )
                        <= 1e-9
                    ):
                        wall += dt
                if terminal:
                    rows.append([sid, n, info["outcome"]])
                    log.write(
                        json.dumps([*rows[-1], seconds, closing, wall], allow_nan=False)
                        + "\n"
                    )
                    break
            else:
                raise RuntimeError("horizon")
    scores(rows, limits)
    return rows


def state_ids(model):
    return dict(
        learner=parent.learner_state(model),
        rng=parent.rng_state(model),
        replay_pos=model.replay_buffer.pos,
        replay_full=model.replay_buffer.full,
    )


def paired(folder, arm, name, witness):
    save(folder / (name + ".json"), witness)
    peer = folder.parent / ARMS[1 - ARMS.index(arm)] / (name + ".json")
    if peer.exists():
        require(read(peer) == witness, "paired " + name)


def counts(model, step, freeze):
    n = max(0, step - 512)
    actor = n - min(n, 9728) if freeze else n
    for opt, k in (
        (model.actor.optimizer, actor),
        (model.critic.optimizer, n),
        (model.ent_coef_optimizer, n),
    ):
        require(
            {int(v["step"]) for v in opt.state.values()} == ({k} if k else set()),
            "native Adam count",
        )
    require(model.num_timesteps == step and model._n_updates == n, "native updates")
    return dict(actor=actor, critic=n, alpha=n)


def cell(folder, arm, pair, cfg, banks, demos):
    folder.mkdir()
    freeze = arm == "freeze"
    pitch = parent.PitchConfig(**cfg["pitch"])
    ledgers = {}
    with (folder / "training.jsonl").open("x", buffering=1) as log:
        env = parent.TrainingEnv(pitch, pair["reset"], banks["train"], log)
        model = parent.SAC(
            "MlpPolicy", env, seed=pair["seed"], device="cpu", **cfg["sac"]
        )
        model.get_env().seed(pair["reset"])
        parent.verify_model(model, cfg, "sac", pair["seed"], 0)
        paired(folder, arm, "initial", state_ids(model))
        fixed = [
            *model.critic.parameters(),
            *model.critic_target.parameters(),
            model.log_ent_coef,
        ]
        before = parent.digest_tensors(fixed)
        rng = parent.rng_state(model)
        require(
            model.target_entropy == -2
            and model.log_ent_coef.item() == 0
            and not model.use_sde,
            "entropy setup",
        )
        cost = parent.fit(model.actor, *demos, pair["fit"])
        save(folder / "supervision.json", cost)
        require(
            parent.digest_tensors(fixed) == before and parent.rng_state(model) == rng,
            "fit isolation",
        )
        counts(model, 0, freeze)
        paired(folder, arm, "prefit", state_ids(model))
        weights = lambda: parent.digest_tensors(model.actor.state_dict().values())
        fitted = weights()
        monitor = attach(model, freeze)
        learn_seconds = eval_seconds = 0.0
        for step in (0, 512, *STEPS[1:]):
            if step:
                t = time.monotonic()
                model.learn(step - model.num_timesteps, reset_num_timesteps=False)
                learn_seconds += time.monotonic() - t
            updates = counts(model, step, freeze)
            require(
                env.total == step
                and model.replay_buffer.pos == step % 100000
                and model.replay_buffer.full == (step >= 100000),
                "buffer or train census",
            )
            if step <= 10240 and freeze:
                require(weights() == fitted, "frozen actor changed")
            if step > 10240:
                require(weights() != fitted, "unmodified post-thaw actor")
            if step == 512:
                paired(
                    folder,
                    arm,
                    "warmup",
                    dict(
                        replay=parent.warm_hash(model),
                        reset_state=env.stream.bit_generator.state,
                    ),
                )
                for seed in (random.seed, np.random.seed, torch.manual_seed):
                    seed(pair["online"])
                continue
            t = time.monotonic()
            witness = state_ids(model)
            actor = parent.frozen_actor(model)
            snap = folder / f"actor-{step}.pt"
            with snap.open("xb") as f:
                torch.save(actor.state_dict(), f)
            for bank in (
                ("diagnostic", "fresh", "adaptive")
                if step == STEPS[-1]
                else ("diagnostic",)
            ):
                rows = evaluate(model, bank, banks[bank], folder, step, actor, pitch)
                ledgers[bank, step] = rows
            if step == 0:
                paired(
                    folder,
                    arm,
                    "initial_diagnostics",
                    dict(sha256=sha(folder / "0-diagnostic.jsonl")),
                )
            if step == 10240 and freeze:
                require(
                    sha(folder / "10240-diagnostic.jsonl")
                    == sha(folder / "0-diagnostic.jsonl"),
                    "freeze deployment parity",
                )
            require(witness == state_ids(model), "eval isolation")
            eval_seconds += time.monotonic() - t
            save(
                folder / f"checkpoint-{step}.json",
                dict(
                    step=step,
                    updates=updates,
                    alpha=model.log_ent_coef.detach().exp().item(),
                    actor_sha=sha(snap),
                    actor_tensor_sha=weights(),
                    evaluation_state=witness,
                    monitor=monitor.report(),
                    online_seconds=learn_seconds,
                    eval_seconds=eval_seconds,
                    training_outcomes=dict(env.outcomes),
                    first_interception=env.first,
                ),
            )
    report = cell_report(ledgers, banks)
    report.update(
        first_training_interception=env.first,
        online_seconds=learn_seconds,
        eval_seconds=eval_seconds,
        training_outcomes=dict(env.outcomes),
        supervision=cost,
        updates=updates,
    )
    save(folder / "report.json", report)


def job(seal):
    reg, demos = verify(seal)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg = read(parent.CONFIG)
    for i, pair in enumerate(reg["pairs"]):
        directory = ART / str(pair["seed"])
        directory.mkdir()
        for arm in (ARMS if i % 2 == 0 else ARMS[::-1]):
            require(shutil.disk_usage(ART).free >= 2**30, "per-cell space")
            print(f"Starting {pair['seed']} {arm}", flush=True)
            cell(directory / arm, arm, pair, cfg, reg["banks"], demos)
    from readback import reconcile

    save(ART / "complete.json", reconcile(ART, reg))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--seal", required=True)
    args = cli.parse_args()
    if args.verify:
        verify(args.seal)
        print("authenticated; no interactions")
    else:
        require(read(ART / "entry.json")["seal"] == args.seal, "supervisor entry")
        job(args.seal)
