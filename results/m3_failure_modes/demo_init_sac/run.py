"""Research-only demonstration initialization, followed by unmodified native SAC.learn."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / "src"), str(HERE.parent / "d1_recovery")]
for var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[var] = "1"

import numpy as np
import torch
from stable_baselines3 import SAC
from football_rl.config import PitchConfig
from football_rl.env import FootballEnv
from football_rl.official import learner_state, rng_state, verify_model
from analysis import ARMS, STEPS, cell_report, decision, fresh_intervals, require
from evidence import save, sha
from supervise import launch_job, boot

ART = ROOT / "artifacts/demo-init-sac-v1"
PYTHON = ROOT.parent / "football-1v1-rl/.venv/bin/python"
CONFIG = ROOT / "configs/m3_official.json"
DATA = ROOT / "results/m4_dataset/transitions.npz"
LABEL = "org.footballrl.demo-init-sac-v1"
CAP = 10800


def read(path):
    return json.loads(path.read_bytes())


def select_demos(arrays):
    where = (arrays["split"] == 0) & np.isin(arrays["behavior"], (0, 1))
    return torch.from_numpy(arrays["obs"][where]), torch.from_numpy(
        arrays["action"][where]
    )


def fit(actor, obs, actions, seed, updates=2000, batch=128):
    """Only shared actor features and mean-head parameters receive MSE gradients."""
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(actor.parameters(), lr=0.0003)
    start = time.monotonic()
    for _ in range(updates):
        idx = rng.integers(len(obs), size=batch)
        mu, _, _ = actor.get_action_dist_params(obs[idx])
        loss = torch.nn.functional.mse_loss(mu.tanh(), actions[idx])
        require(torch.isfinite(loss).item(), "nonfinite imitation loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    opt.zero_grad(set_to_none=True)
    return dict(
        updates=updates,
        rows_drawn=updates * batch,
        elapsed_s=time.monotonic() - start,
        last_batch_mse=float(loss.detach()),
    )


def digest_tensors(items):
    h = hashlib.sha256()
    for t in items:
        array = t.detach().cpu().contiguous().numpy()
        require(np.isfinite(array).all(), "nonfinite parameter")
        h.update(array.tobytes())
    return h.hexdigest()


def optimizers(model, step):
    n = max(0, step - 512)
    for opt in (
        model.actor.optimizer,
        model.critic.optimizer,
        model.ent_coef_optimizer,
    ):
        counts = {int(x["step"].item()) for x in opt.state.values()}
        require(counts == ({n} if n else set()), "native Adam count")
    require(model._n_updates == n and model.num_timesteps == step, "native step count")
    return n


class TrainingEnv(FootballEnv):
    def __init__(self, pitch, stream, bank, log):
        super().__init__(pitch)
        self.stream = np.random.default_rng(stream)
        self.bank_limits = bank
        self.total = 0
        self.outcomes = Counter()
        self.first = None
        self.log = log

    def reset(self, **kwargs):
        sid = int(self.stream.integers(*self.bank_limits))
        self.fixed_opponent = ("direct", "dribbling")[sid % 2]
        return super().reset(seed=sid, options={"scenario_id": sid})

    def step(self, action):
        require(self.total < STEPS[-1], "training ceiling")
        result = super().step(action)
        self.total += 1
        _, _, terminal, truncated, info = result
        require(not truncated, "training truncation")
        if terminal:
            o = info["outcome"]
            self.outcomes[o] += 1
            if o == "interception" and self.first is None:
                self.first = self.total
            self.log.write(
                json.dumps([self.total, info["scenario_id"], info["steps"], o]) + "\n"
            )
        return result


def frozen_actor(model):
    # Build a separate inference actor. Native training caches non-leaf distribution tensors.
    with torch.random.fork_rng(devices=[]):
        copy = model.policy.make_actor()
    copy.load_state_dict(model.actor.state_dict(), strict=True)
    return copy.requires_grad_(False).eval()


def evaluate(actor, pitch, bank, adaptive, path):
    envs = [
        FootballEnv(pitch, opponent=k)
        for k in (("adaptive", "adaptive") if adaptive else ("direct", "dribbling"))
    ]
    rows = []
    with path.open("x", buffering=1) as f, torch.inference_mode():
        for sid in range(*bank):
            env = envs[sid % 2]
            obs, info = env.reset(seed=sid, options={"scenario_id": sid})
            require(
                info["scenario_id"] == sid
                and info["opponent_id"] == env.fixed_opponent,
                "eval binding",
            )
            for n in range(1, 161):
                action = actor.predict(obs, deterministic=True)[0]
                obs, _, terminal, trunc, info = env.step(action)
                require(not trunc, "eval truncation")
                if terminal:
                    row = [sid, n, info["outcome"]]
                    f.write(json.dumps(row) + "\n")
                    rows.append(row)
                    break
            else:
                raise ValueError("eval horizon")
    require(
        rows == [json.loads(s) for s in path.read_text().splitlines()],
        "ledger readback",
    )
    return rows


def warm_hash(model):
    b = model.replay_buffer
    require(b.pos == 512 and not b.full, "warm-up cursor")
    h = hashlib.sha256()
    for k in (
        "observations",
        "actions",
        "rewards",
        "next_observations",
        "dones",
        "timeouts",
    ):
        h.update(getattr(b, k)[:512].tobytes())
    return h.hexdigest()


def paired_witness(folder, arm, name, value):
    save(folder / (name + ".json"), value)
    peer = folder.parent / next(a for a in ARMS if a != arm) / (name + ".json")
    if peer.exists():
        require(read(peer) == value, "unmatched " + name)


def cell(folder, arm, pair, banks, cfg, demos):
    folder.mkdir()
    pitch = PitchConfig(**cfg["pitch"])
    ledgers = {}
    with (folder / "training.jsonl").open("x", buffering=1) as log:
        env = TrainingEnv(pitch, pair["reset"], banks["train"], log)
        model = SAC("MlpPolicy", env, seed=pair["seed"], device="cpu", **cfg["sac"])
        model.get_env().seed(pair["reset"])
        verify_model(model, cfg, "sac", pair["seed"], 0)
        require(
            model.target_entropy == -2 and model.log_ent_coef.exp().item() == 1,
            "initial temperature",
        )
        paired_witness(
            folder,
            arm,
            "initial",
            dict(policy=learner_state(model), rng=rng_state(model)),
        )
        frozen = (
            list(model.critic.state_dict().values())
            + list(model.critic_target.state_dict().values())
            + [model.log_ent_coef]
        )
        fixed_hash = digest_tensors(frozen)
        rng_before = rng_state(model)
        with torch.no_grad():
            scales = model.actor.get_action_dist_params(demos[0][:64])[1].clone()
        cost = (
            fit(model.actor, *demos, pair["supervised"])
            if arm == "demo"
            else dict(updates=0, rows_drawn=0, elapsed_s=0)
        )
        require(
            rng_state(model) == rng_before and digest_tensors(frozen) == fixed_hash,
            "fit isolation",
        )
        require(
            model.replay_buffer.pos == 0 and not model.replay_buffer.full,
            "empty online replay",
        )
        optimizers(model, 0)
        with torch.no_grad():
            drift = (
                (scales - model.actor.get_action_dist_params(demos[0][:64])[1])
                .abs()
                .mean()
                .item()
            )
        save(
            folder / "pretraining.json",
            dict(
                cost=cost,
                mean_abs_log_std_change_on_first_64=drift,
                fixed_sha256=fixed_hash,
                postfit=learner_state(model),
            ),
        )
        online_seconds = evaluation_seconds = 0.0
        for step in (0, 512, *STEPS[1:]):
            if step:
                started = time.monotonic()
                model.learn(step - model.num_timesteps, reset_num_timesteps=False)
                online_seconds += time.monotonic() - started
            updates = optimizers(model, step)
            require(
                env.total == step
                and model.replay_buffer.pos == step % model.buffer_size
                and model.replay_buffer.full == (step >= model.buffer_size),
                "training census",
            )
            if step == 512:
                paired_witness(
                    folder,
                    arm,
                    "warmup",
                    dict(
                        replay=warm_hash(model),
                        reset_state=env.stream.bit_generator.state,
                    ),
                )
                # Native Torch policy sampling and NumPy uniform replay use independent arm streams.
                online = pair[arm + "_online"]
                torch.manual_seed(online)
                np.random.seed(online)
                random.seed(online)
                continue
            started = time.monotonic()
            state = learner_state(model)
            rng = rng_state(model)
            actor = frozen_actor(model)
            with (folder / f"actor-{step}.pt").open("xb") as f:
                torch.save(actor.state_dict(), f)
            for bank in (
                ("diagnostic", "fresh", "adaptive")
                if step == STEPS[-1]
                else ("diagnostic",)
            ):
                ledgers[bank, step] = evaluate(
                    actor,
                    pitch,
                    banks[bank],
                    bank == "adaptive",
                    folder / f"{step}-{bank}.jsonl",
                )
            require(
                rng_state(model) == rng and learner_state(model) == state,
                "evaluation isolation",
            )
            evaluation_seconds += time.monotonic() - started
            save(
                folder / f"checkpoint-{step}.json",
                dict(
                    step=step,
                    updates_each=updates,
                    cumulative_online_s=online_seconds,
                    cumulative_evaluation_and_snapshot_s=evaluation_seconds,
                    replay_pos=model.replay_buffer.pos,
                    actual_alpha=float(model.log_ent_coef.detach().exp()),
                    online_training_outcomes=dict(env.outcomes),
                    first_training_interception=env.first,
                    learner_sha256=state,
                    actor_file_sha256=sha(folder / f"actor-{step}.pt"),
                ),
            )
    report = cell_report(ledgers, banks)
    report.update(
        first_training_interception=env.first,
        training_outcomes={
            k: env.outcomes[k] for k in ("goal", "save", "miss", "interception")
        },
        training_interception_fraction=env.outcomes["interception"]
        / sum(env.outcomes.values()),
        online_seconds=online_seconds,
        evaluation_and_snapshot_seconds=evaluation_seconds,
        completed_training_episodes=sum(env.outcomes.values()),
        pretraining_cost=cost,
    )
    save(folder / "report.json", report)
    return report


def verify_inputs(seal):
    from importlib.metadata import version
    from importlib.util import find_spec

    require(
        sys.flags.isolated
        and __debug__
        and sys.version_info[:3] == (3, 11, 4)
        and Path(sys.executable) == PYTHON,
        "pinned isolated interpreter",
    )
    registration = HERE / "registration.json"
    require(sha(registration) == seal, "registration digest")
    for path, expected in read(registration)["files"].items():
        require(sha(ROOT / path) == expected, path)
    runtime = read(HERE.parent / "gate_d1/runtime.json")
    for pkg, v in runtime["versions"].items():
        require(version(pkg) == v, pkg)
    for mod, h in runtime["modules"].items():
        path = Path(find_spec(mod).origin).resolve()
        if mod.startswith("football_rl."):
            require(
                path == ROOT / "src" / (mod.replace(".", "/") + ".py"), mod + " import"
            )
        require(sha(path) == h, mod)
    with np.load(DATA, allow_pickle=False) as arrays:
        obs, actions = select_demos(arrays)
        counts = [
            int(np.sum((arrays["split"] == 0) & (arrays["behavior"] == b)))
            for b in (0, 1)
        ]
        require(
            counts == [3483, 1711]
            and obs.shape == (5194, 14)
            and actions.shape == (5194, 2),
            "strong-demo census",
        )
        part = dict(read(DATA.parent / "partition.json"))
        require(
            all(
                part[int(sid)] == int(split)
                for sid, split in zip(arrays["scenario_id"], arrays["split"])
            ),
            "partition identity",
        )
    return obs, actions


def run_job(seal):
    launched = read(ART / "launch.json")
    require(
        os.getppid() == 1
        and os.getpid() == os.getpgrp()
        and launched["seal"] == seal
        and launched["label"] == LABEL
        and launched["boot"] == boot(),
        "launchd identity",
    )
    save(
        ART / "identity.json",
        dict(pid=os.getpid(), pgid=os.getpgrp(), parent=os.getppid(), boot=boot()),
    )

    def stop(sig, frame):
        raise RuntimeError(f"job signal {sig}")

    for sig in (signal.SIGALRM, signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    try:
        remaining = launched["deadline_mono"] - time.monotonic() - 5
        require(remaining > 0, "expired job")
        signal.setitimer(signal.ITIMER_REAL, remaining)
        demos = verify_inputs(seal)
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        cfg = read(CONFIG)
        banks = read(HERE / "allocations.json")["reservation"]
        reports = {}
        for i, pair in enumerate(banks["pairs"]):
            seed = str(pair["seed"])
            folder = ART / seed
            folder.mkdir()
            reports[seed] = {}
            for arm in (ARMS if i % 2 == 0 else ARMS[::-1]):
                require(shutil.disk_usage(ART).free >= 2**30, "free storage")
                print(f"Starting {seed} {arm}", flush=True)
                reports[seed][arm] = cell(folder / arm, arm, pair, banks, cfg, demos)
        answer = decision(reports)
        answer["conditional_fresh_ci95_pp"] = fresh_intervals(
            ART, banks["pairs"], banks["fresh"]
        )
        total_eval = sum(
            x["steps"]
            for cells in reports.values()
            for v in cells.values()
            for x in [*v["curve"], *v["terminal"].values()]
        )
        save(
            ART / "complete.json",
            dict(
                decision=answer,
                training_steps=6 * STEPS[-1],
                native_updates_each_optimizer=6 * (STEPS[-1] - 512),
                supervised_updates=6000,
                supervised_row_draws=768000,
                eval_encounters=4200,
                eval_steps=total_eval,
                elapsed_s=time.monotonic() - launched["started_mono"],
                seal=seal,
            ),
        )
    except BaseException as exc:
        if not (ART / "complete.json").exists():
            save(
                ART / "stopped.json",
                dict(
                    reason=repr(exc),
                    elapsed_s=time.monotonic() - launched["started_mono"],
                ),
            )
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def main():
    ap = argparse.ArgumentParser()
    m = ap.add_mutually_exclusive_group(required=True)
    m.add_argument("--verify-only", action="store_true")
    m.add_argument("--release", metavar="APPROVED_SHA256")
    m.add_argument("--job", metavar="SHA256")
    args = ap.parse_args()
    if args.job:
        run_job(args.job)
        return
    seal = args.release or sha(HERE / "registration.json")
    verify_inputs(seal)
    require(not ART.exists(), "occupied exclusive output")
    if args.verify_only:
        print(json.dumps(dict(seal=seal, eligible_rows=5194, updates=0, encounters=0)))
        return
    require(shutil.disk_usage(ROOT).free >= 2 * 2**30, "entry storage")
    launch_job(
        ART, LABEL, [str(PYTHON), "-IB", str(HERE / "run.py"), "--job", seal], CAP, seal
    )


if __name__ == "__main__":
    main()
