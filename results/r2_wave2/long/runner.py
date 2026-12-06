"""R2c fixed CPU allocation. The empirical entry point requires a live R6 long-lane claim."""

import argparse
import hashlib
import importlib.metadata
import platform
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / "src")]
import numpy as np
import torch
import psutil
from football_rl.official import (
    MODELS,
    checked_config,
    learner_state,
    rng_state,
    verify_model,
    require,
)
from football_rl.ppo_actions import TransformedPolicy
from football_rl.training import bounded_prediction, load_checkpoint, optimizer_counts
from football_rl.config import PitchConfig
from football_rl.env import FootballEnv

PLAN = json.loads((HERE / "plan.json").read_bytes())
OUT = ROOT / "artifacts/r2c-long-v1"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, value):
    # Ensure the final receipt cannot be mistaken for a partially written document.
    text = json.dumps(value, allow_nan=False, indent=2) + "\n"
    pending = path.with_suffix(".pending")
    with pending.open("x") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.link(pending, path)
    pending.unlink()


def cells(plan):
    return [(pair, algo) for pair in plan["pairs"] for algo in pair["order"]]


class Stream(FootballEnv):
    def __init__(self, pitch, pair, limits, budget, episode_log, actions):
        super().__init__(pitch)
        self.limits = limits
        self.budget = budget
        self.log = episode_log
        self.action_log = actions
        self.seq = np.random.default_rng(pair["resets"])
        self.total = 0
        self.started = 0
        self.start_step = 0

    def reset(self, *, seed=None, options=None):
        sid = int(self.seq.integers(*self.limits))
        self.fixed_opponent = ("direct", "dribbling")[sid % 2]
        o, info = super().reset(seed=sid, options={"scenario_id": sid})
        require(
            info["scenario_id"] == sid and info["opponent_id"] == self.fixed_opponent,
            "training start",
        )
        self.started += 1
        self.start_step = self.total
        self.log.write(json.dumps(["reset", self.total, sid]) + "\n")
        return o, info

    def step(self, action):
        require(self.total < self.budget, "training budget")
        require(self.action_space.contains(action), "invalid submitted action")
        self.action_log.write(np.asarray(action, dtype="<f4").tobytes())
        result = super().step(action)
        self.total += 1
        if result[2] or result[3]:
            info = result[-1]
            require(info["steps"] == self.total - self.start_step, "episode steps")
            self.log.write(
                json.dumps(
                    [
                        "end",
                        self.total,
                        info["scenario_id"],
                        info["steps"],
                        info["outcome"],
                    ]
                )
                + "\n"
            )
        return result


def counts(model, algo):
    if model.num_timesteps == 0:
        opts = (
            [model.policy.optimizer]
            if algo == "ppo"
            else [
                model.actor.optimizer,
                model.critic.optimizer,
                model.ent_coef_optimizer,
            ]
        )
        require(all(not o.state for o in opts), "nonempty initial Adam")
        return {
            k: 0
            for k in (
                ("actor_value",)
                if algo == "ppo"
                else ("actor", "twin_critic", "temperature")
            )
        }
    return optimizer_counts(model)


def construct(cfg, algo, env, pair):
    policy = TransformedPolicy if algo == "ppo" else "MlpPolicy"
    model = MODELS[algo](policy, env, device="cpu", seed=pair["init"], **cfg[algo])
    verify_model(model, cfg, algo, pair["init"], 0)
    random.seed(pair["online"])
    np.random.seed(pair["online"])
    torch.manual_seed(pair["online"])
    model.action_space.seed(pair["online"])
    return model


def train(path, cfg, pitch, pair, algo):
    path.mkdir()
    require(
        shutil.disk_usage(path).free >= 2**30
        and psutil.virtual_memory().available >= 2**31,
        "cell resources",
    )
    budget = PLAN["budget"]
    with (
        (path / "episodes.jsonl").open("x", buffering=1) as episodes,
        (path / "training_actions.f32").open("xb") as actions,
    ):
        env = Stream(
            pitch,
            pair,
            PLAN["candidate_ids_half_open"]["train"],
            budget["training_steps_per_cell"],
            episodes,
            actions,
        )
        model = construct(cfg, algo, env, pair)
        reads = 0
        if algo == "ppo":
            native_get = model.rollout_buffer.get

            def recorded_get(*args, **kwargs):
                nonlocal reads
                for batch in native_get(*args, **kwargs):
                    reads += len(batch.actions)
                    yield batch

            model.rollout_buffer.get = recorded_get
        elapsed = 0.0
        for step in budget["checkpoint_steps"]:
            if step:
                start = time.monotonic()
                model.learn(step - model.num_timesteps, reset_num_timesteps=False)
                elapsed += time.monotonic() - start
            verify_model(model, cfg, algo, pair["init"], step)
            require(env.total == step, "training interactions")
            c = counts(model, algo)
            if algo == "sac":
                require(
                    model.replay_buffer.pos == step % model.buffer_size
                    and bool(model.replay_buffer.full) == (step >= model.buffer_size),
                    "SAC cyclic replay cursor",
                )
                require(
                    all(n == max(0, step - 512) for n in c.values()),
                    "SAC optimizer counters",
                )
            else:
                require(
                    c["actor_value"] * 256 <= reads <= step * 10,
                    "PPO optimizer row census",
                )
            ck = path / f"model-{step}.zip"
            state = learner_state(model)
            rng = rng_state(model)
            model.save(ck)
            require(
                learner_state(model) == state and rng == rng_state(model),
                "checkpoint isolation",
            )
            write(
                path / f"state-{step}.json",
                dict(
                    algo=algo,
                    pair=pair["pair"],
                    step=step,
                    seconds=elapsed,
                    started=env.started,
                    partial_steps=step - env.start_step,
                    checkpoint_sha256=digest(ck),
                    learner_sha256=state,
                    optimizer=c,
                    sb3_updates=int(model._n_updates),
                    rng=rng,
                    episode_rng=env.seq.bit_generator.state,
                    ppo_read_rows=reads if algo == "ppo" else None,
                    replay_draws=c.get("actor", 0) * 64,
                ),
            )
        env.close()


def assess(path, cfg, pitch, pair, algo):
    banks = PLAN["candidate_ids_half_open"]
    with (
        (path / "assessment.jsonl").open("x", buffering=1) as log,
        (path / "assessment_actions.f32").open("xb") as actions,
        torch.inference_mode(),
    ):
        for step in PLAN["budget"]["checkpoint_steps"]:
            snap = json.loads((path / f"state-{step}.json").read_bytes())
            ck = path / f"model-{step}.zip"
            require(digest(ck) == snap["checkpoint_sha256"], "snapshot custody")
            model = load_checkpoint(MODELS[algo], ck, "cpu")
            verify_model(model, cfg, algo, pair["init"], step)
            require(
                learner_state(model) == snap["learner_sha256"]
                and counts(model, algo) == snap["optimizer"],
                "reloaded checkpoint",
            )
            for bank in (
                ("diagnostic", "fresh_iid", "fresh_adaptive")
                if step in (204800, 409600)
                else ("diagnostic",)
            ):
                for sid in range(*banks[bank]):
                    opp = (
                        "adaptive"
                        if bank == "fresh_adaptive"
                        else ("direct", "dribbling")[sid % 2]
                    )
                    env = FootballEnv(pitch, opponent=opp)
                    obs, info = env.reset(seed=sid, options={"scenario_id": sid})
                    require(
                        (info["scenario_id"], info["opponent_id"]) == (sid, opp),
                        "evaluation binding",
                    )
                    for n in range(1, 161):
                        action = bounded_prediction(model, obs)
                        actions.write(np.asarray(action, dtype="<f4").tobytes())
                        obs, _, term, trunc, info = env.step(action)
                        if term or trunc:
                            require(n == info["steps"], "evaluation steps")
                            log.write(
                                json.dumps([step, bank, sid, opp, n, info["outcome"]])
                                + "\n"
                            )
                            break
                    else:
                        raise RuntimeError("evaluation horizon")
                    env.close()
            require(
                learner_state(model) == snap["learner_sha256"], "deployment isolation"
            )


def execute(output):
    from readback import reconcile

    cfg = checked_config(ROOT)
    pitch = PitchConfig(**cfg["pitch"])
    write(
        output / "entry.json",
        dict(
            plan_sha256=digest(HERE / "plan.json"),
            pid=os.getpid(),
            start_unix=time.time(),
            clock=time.monotonic(),
            torch=str(torch.__version__),
            registration_sha256=digest(HERE / "registration.json"),
            config_sha256=digest(ROOT / "configs/m3_official.json"),
            matched_control_family="frozen-v1-pure-online",
            rng_design=PLAN["pairs"],
        ),
    )
    for pair, algo in cells(PLAN):
        train(output / f"pair-{pair['pair']}-{algo}", cfg, pitch, pair, algo)
    # All retrospective deployment starts follow the last fixed training step.
    t = time.monotonic()
    for pair, algo in cells(PLAN):
        path = output / f"pair-{pair['pair']}-{algo}"
        started = time.monotonic()
        assess(path, cfg, pitch, pair, algo)
        write(path / "eval-clock.json", {"seconds": time.monotonic() - started})
    result = reconcile(output, PLAN)
    write(output / "readback.json", result)
    write(
        output / "complete.json",
        dict(
            training_steps=result["totals"]["training_steps"],
            assessment_steps=result["totals"]["assessment_steps"],
            assessment_encounters=result["totals"]["assessment_encounters"],
            readback_sha256=digest(output / "readback.json"),
            assessment_and_readback_seconds=time.monotonic() - t,
        ),
    )


def validate_seal():
    manifest = json.loads((HERE / "registration.json").read_bytes())
    require(platform.python_version() == manifest["runtime"]["python"], "pinned Python")
    for name, expected in manifest["runtime"]["packages"].items():
        require(
            importlib.metadata.version(name) == expected, "runtime mismatch: " + name
        )
    for rel, h in manifest["files"].items():
        require(digest(ROOT / rel) == h, "changed sealed input: " + rel)
    return manifest


def require_protected_window():
    # R6's enter journal binds the exact approved worker PID, package, commit, and inputs.
    records = ROOT.parent / "coordination/wave2/scheduler/events"
    events = [json.loads(p.read_bytes()) for p in sorted(records.glob("*.json"))]
    me = psutil.Process()
    entered = [
        e
        for e in events
        if e["kind"] == "enter"
        and e["job"] == "r2c"
        and e["worker"] == [me.pid, me.create_time()]
    ]
    require(len(entered) == 1, "requires R6 protected-window entry")
    claim = entered[0]["claim"]
    acquired = next(e for e in events if e["kind"] == "acquire" and e["claim"] == claim)
    require(
        acquired["lane"] == "long" and acquired["end_unix"] > time.time(),
        "invalid protected window",
    )
    require(
        not any(e["kind"] == "release" and e["claim"] == claim for e in events),
        "released window",
    )
    require(
        torch.get_num_threads() == torch.get_num_interop_threads() == 1,
        "one CPU thread",
    )
    require(
        shutil.disk_usage(ROOT).free >= 2**31
        and psutil.virtual_memory().available >= 2**31,
        "entry resources",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--protected-window", action="store_true")
    args = parser.parse_args()
    validate_seal()
    if args.protected_window:
        require_protected_window()
        OUT.mkdir(parents=True, exist_ok=False)
        try:
            execute(OUT)
        except BaseException as err:
            write(OUT / "stopped.json", dict(error=repr(err), time_unix=time.time()))
            raise
    else:
        print("Verified protected-window R2c inputs. No execution.")
