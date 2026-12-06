"""One-shot R6 throughput worker. Launch only via supervise.py with the published seal."""

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import numpy as np
import psutil
import torch

from football_rl import env as science
from football_rl.config import PitchConfig
from football_rl.evaluation import rollout
from football_rl.official import (
    MODELS,
    TransformedPolicy,
    checked_config,
    learner_state,
    model_recipe,
    provenance,
    require,
    verify_model,
)
from football_rl.training import bounded_prediction, load_checkpoint, optimizer_counts

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def dump(path, obj):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_seal(seal):
    reg = HERE / "registration.json"
    require(digest(reg) == seal, "registration digest")
    spec = json.loads(reg.read_bytes())
    for name, expected in spec["sha256"].items():
        require(digest(ROOT / name) == expected, f"sealed input {name}")
    require(
        Path(science.__file__).resolve() == ROOT / "src/football_rl/env.py",
        "source import root",
    )
    require(
        not subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT
        ),
        "modified tracked files",
    )
    return spec


class PilotEnv(science.FootballEnv):
    def __init__(self, pitch, ids, limit, stream=None, journal=None):
        super().__init__(pitch)
        self.ids, self.limit, self.total = ids, limit, 0
        self.stream = None if stream is None else np.random.default_rng(stream)
        self.starts, self.ends = [], []
        self.journal = journal

    def reset(self, *, seed=None, options=None):
        if self.stream is None:
            sid = (options or {}).get("scenario_id")
            require(
                len(self.starts) < len(self.ids) and sid == self.ids[len(self.starts)],
                "evaluation allow-list/order",
            )
        else:
            require(not options, "training reset override")
            sid = int(self.stream.integers(self.ids.start, self.ids.stop))
        require(sid in self.ids, "scenario outside registered range")
        self.fixed_opponent = ("direct", "dribbling")[sid % 2]
        if self.journal:
            self.journal.write(json.dumps([self.total, sid]) + "\n")
        self.starts.append(sid)
        return super().reset(seed=seed, options={"scenario_id": sid})

    def step(self, action):
        require(self.total < self.limit, "interaction ceiling")
        ret = super().step(action)
        self.total += 1
        if ret[2] or ret[3]:
            self.ends.append(
                [self.scenario_id, self.total, ret[4]["steps"], ret[4]["outcome"]]
            )
        return ret


def hardware():
    mps = torch.backends.mps
    if sys.platform == "darwin":
        cpu = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    elif sys.platform.startswith("linux"):
        cpu = next(
            (
                l.split(":", 1)[1].strip()
                for l in Path("/proc/cpuinfo").read_text().splitlines()
                if l.startswith("model name")
            ),
            platform.machine(),
        )
    else:
        cpu = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor).Name",
            ],
            text=True,
        ).strip()
    blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
    return dict(
        platform=platform.platform(),
        machine=platform.machine(),
        cpu=cpu,
        physical_cores=psutil.cpu_count(logical=False),
        logical_cores=psutil.cpu_count(),
        ram=psutil.virtual_memory().total,
        available_ram=psutil.virtual_memory().available,
        disk_total=psutil.disk_usage(str(ROOT)).total,
        disk_free=psutil.disk_usage(str(ROOT)).free,
        mps_built=mps.is_built(),
        mps_available=mps.is_available(),
        cuda_build=torch.version.cuda,
        cuda_available=torch.cuda.is_available(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        blas={k: blas.get(k) for k in ("name", "version", "openblas configuration")},
        torch_parallel=torch.__config__.parallel_info(),
        thread_env={
            k: os.getenv(k)
            for k in [
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "BLIS_NUM_THREADS",
            ]
        },
    )


def synchronize(device):
    if device == "mps":
        torch.mps.synchronize()


def verify_recipe(model, cfg, name, spec, device):
    if device == "cpu":
        return verify_model(model, cfg, name, spec["policy_seed"], spec["steps"])
    expected = dict(cfg["algorithms"][name])
    if name == "sac":
        expected["policy"] = MODELS[name].policy_aliases[expected["policy"]].__name__
    require(
        model_recipe(model) == expected and type(model) is MODELS[name],
        "backend recipe",
    )
    require(
        model.device.type == device
        and model.num_timesteps == spec["steps"]
        and model.seed == spec["policy_seed"]
        and not model.use_sde,
        "backend metadata",
    )


def cell(name, spec, assignment, cfg, path):
    start = perf_counter()
    require(
        psutil.virtual_memory().available >= spec["ram_min"]
        and psutil.disk_usage(str(path.parent)).free >= spec["disk_min"],
        "cell resources",
    )
    pitch = PitchConfig(**cfg["pitch"])
    path.mkdir()
    train_log = (path / "training_resets.jsonl").open("x", buffering=1)
    train = PilotEnv(
        pitch,
        range(*spec["train"]),
        spec["steps"],
        spec["stream_seed"],
        journal=train_log,
    )
    device = assignment["backend"]
    model = MODELS[name](
        TransformedPolicy if name == "ppo" else "MlpPolicy",
        train,
        device=device,
        seed=spec["policy_seed"],
        **cfg[name],
    )
    # The episode RNG is independent of SB3 constructor/reset seeds.
    panel = np.linspace(
        train.observation_space.low, train.observation_space.high, 64, dtype=np.float32
    )
    initial = learner_state(model)
    init_actions = bounded_batch(model, panel)
    synchronize(device)
    before = perf_counter()
    model.learn(spec["steps"])
    synchronize(device)
    trained = perf_counter()
    verify_recipe(model, cfg, name, spec, device)
    require(train.total == spec["steps"], "actual training steps")
    counts = optimizer_counts(model)
    if name == "sac":
        require(
            counts == dict.fromkeys(("actor", "twin_critic", "temperature"), 3584),
            "native SAC work",
        )
    else:
        require(0 < counts["actor_value"] <= 160, "native PPO work")
    state = learner_state(model)
    train_log.close()
    ck = path / "checkpoint.zip"
    model.save(ck)
    restored = load_checkpoint(MODELS[name], ck, device)
    verify_recipe(restored, cfg, name, spec, device)
    require(
        learner_state(restored) == state and optimizer_counts(restored) == counts,
        "reload state/optimizer",
    )
    endpoint = bounded_batch(model, panel)
    np.testing.assert_array_equal(endpoint, bounded_batch(restored, panel))
    ids = range(*assignment["eval"])
    eval_log = (path / "evaluation_resets.jsonl").open("x", buffering=1)
    ev = PilotEnv(pitch, ids, len(ids) * 160, journal=eval_log)
    synchronize(device)
    eval_start = perf_counter()
    rows = [
        rollout(ev, lambda obs: bounded_prediction(restored, obs), sid).info
        for sid in ids
    ]
    synchronize(device)
    eval_end = perf_counter()
    eval_log.close()
    require(
        ev.starts == list(ids)
        and ev.total == sum(x["steps"] for x in rows)
        and len(ev.ends) == 32,
        "evaluation census",
    )
    require(learner_state(restored) == state, "inference mutated weights")
    expected = (
        np.random.default_rng(spec["stream_seed"])
        .integers(*spec["train"], len(train.starts))
        .tolist()
    )
    require(train.starts == expected, "training stream prefix")
    ledger = dict(
        starts=train.starts,
        training_ends=train.ends,
        training_steps=train.total,
        evaluation=rows,
    )
    dump(path / "ledger.json", ledger)
    read = json.loads((path / "ledger.json").read_bytes())
    require(read == ledger, "ledger readback")
    result = dict(
        algorithm=name,
        train_steps=train.total,
        train_starts=len(train.starts),
        eval_episodes=len(rows),
        eval_steps=ev.total,
        optimizer_steps=counts,
        rows_per_optimizer={k: v * cfg[name]["batch_size"] for k, v in counts.items()},
        sb3_updates=model._n_updates,
        shared_replay_rows=(counts["actor"] * 64 if name == "sac" else 0),
        train_s=trained - before,
        eval_s=eval_end - eval_start,
        setup_s=before - start,
        introduction_state=initial,
        final_state=state,
        checkpoint_sha256=digest(ck),
        ledger_sha256=digest(path / "ledger.json"),
        eval_outcomes=dict(Counter(r["outcome"] for r in rows)),
        initial_probe=init_actions.tolist(),
        endpoint_probe=endpoint.tolist(),
    )
    train.close()
    ev.close()
    result["cell_wall_s"] = perf_counter() - start
    result["train_steps_per_s"] = train.total / result["train_s"]
    result["eval_steps_per_s"] = ev.total / result["eval_s"]
    result["eval_episodes_per_s"] = len(rows) / result["eval_s"]
    dump(path / "receipt.json", result)
    return result


def bounded_batch(model, panel):
    a = model.predict(panel, deterministic=True)[0]
    require(
        a.shape == (len(panel), 2) and np.isfinite(a).all() and (abs(a) <= 1).all(),
        "static actions",
    )
    return a


def worker(label, seal, out):
    spec = check_seal(seal)
    a = spec["devices"][label]
    require(
        platform.system() == a["os"] and platform.machine().lower() in a["arch"],
        "device slot",
    )
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    raw = hardware()
    require(
        a["backend"] == "cpu"
        or (raw["mps_available"] and os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") == "0"),
        "native backend",
    )
    raw.update(
        backend=a["backend"],
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        mps_fallback=os.getenv("PYTORCH_ENABLE_MPS_FALLBACK"),
        torch_interop=torch.get_num_interop_threads(),
    )
    require(
        all(v == "1" for v in raw["thread_env"].values()),
        "numerical thread environment",
    )
    cfg = checked_config(ROOT)
    source = provenance(ROOT)
    dump(out / "hardware.json", raw)
    dump(out / "provenance.json", source)
    results = [cell(n, spec, a, cfg, out / n) for n in a["order"]]
    # Independent archive readback for both cells before completion.
    for r in results:
        d = out / r["algorithm"]
        require(
            digest(d / "checkpoint.zip") == r["checkpoint_sha256"]
            and digest(d / "ledger.json") == r["ledger_sha256"],
            "final readback hash",
        )
    dump(
        out / "readback.json",
        dict(
            slot=label,
            seal=seal,
            runs=[
                {k: v for k, v in r.items() if not k.endswith("_probe")}
                for r in results
            ],
        ),
    )


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("worker requires sealed supervisor launch")
    label, seal, dest = sys.argv[1:]
    out = Path(dest)
    require(
        out.resolve() == ROOT / "artifacts/r6-v1" / label
        and (out / "entry.json").is_file()
        and not (out / "hardware.json").exists(),
        "one-shot custody",
    )
    worker(label, seal, out)
