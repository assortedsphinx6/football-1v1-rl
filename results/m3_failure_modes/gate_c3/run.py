"""Owner-released C3 evaluation; importing this module never creates a scenario."""

import argparse
from dataclasses import asdict
import hashlib
from importlib.metadata import version
from importlib.util import find_spec
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / "src")]
for name in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[name] = "1"

import numpy as np
import torch
from stable_baselines3.sac.policies import SACPolicy
from football_rl.config import PitchConfig
from football_rl.env import FootballEnv, bounded_action, keeper_motion
from football_rl.evaluation import positioning_keeper
from football_rl.geometry import contact_fraction, field_crossing, first_event
from analyze import analyze, opportunity, require, summarize


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, allow_nan=False, indent=2)
        f.write("\n")


def fixture(seed, env, recipe):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        policy = SACPolicy(
            env.observation_space,
            env.action_space,
            lambda _: 0.0,
            optimizer_class=lambda *a, **kw: None,
            **recipe["policy_kwargs"],
        )
    policy.set_training_mode(False)
    policy.requires_grad_(False)
    return policy


def fingerprint(policy):
    h = hashlib.sha256()
    for name, t in policy.state_dict().items():
        h.update(name.encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def noise_path(master, seed, sid, rep, steps):
    rng = np.random.default_rng(np.random.SeedSequence([master, seed, sid, rep]))
    return rng.standard_normal((steps, 2), dtype=np.float32)


def innovations(eta, rho):
    eps = eta.copy()
    for t in range(1, len(eps)):
        eps[t] = rho * eps[t - 1] + math.sqrt(1 - rho * rho) * eta[t]
    return eps


def action(policy, obs, eps):
    x = torch.as_tensor(obs[None])
    mu, log_std, kwargs = policy.actor.get_action_dist_params(x)
    dist = policy.actor.action_dist.proba_distribution(mu, log_std, **kwargs).distribution
    latent = dist.mean + dist.stddev * torch.as_tensor(eps[None])
    submitted = policy.unscale_action(torch.tanh(latent).detach().numpy())[0]
    return submitted, dict(
        mu=mu[0].tolist(), log_std=log_std[0].tolist(), latent=latent[0].tolist()
    )


def state(s):
    return {
        key: getattr(s, key).tolist()
        for key in ("attacker", "attacker_v", "ball", "ball_v", "keeper", "keeper_v")
    } | dict(shot=bool(s.shot), time=float(s.time))


def check_geometry(old, new, pitch, planned, frac, outcome):
    delta = new.ball_v * pitch.dt
    # Start overlap terminates at u=0 before any release or velocity change.
    if frac == 0 and outcome in ("interception", "save"):
        require(np.linalg.norm(old.ball - old.keeper) <= pitch.reach + 1e-7, "initial overlap")
    else:
        contact = contact_fraction(
            old.ball - old.keeper, delta - (planned - old.keeper), pitch.reach
        )
        crossing = field_crossing(old.ball, delta, pitch, new.target_y)
        expected_u, expected_outcome = first_event(contact, crossing, new.shot)
        require(abs(expected_u - frac) < 1e-8 and expected_outcome == outcome, "first event")
    np.testing.assert_allclose(new.ball, old.ball + frac * delta, atol=1e-8, rtol=0)
    np.testing.assert_allclose(
        new.keeper, old.keeper + frac * (planned - old.keeper), atol=1e-9, rtol=0
    )


def play(env, sid, controller, folder, key, counters, limits, noise=None):
    """Stream actual intervals to an exclusive file and reduce its persisted rows."""
    require(counters["encounters"] < limits["encounters"], "encounter ceiling")
    counters["encounters"] += 1
    obs, info = env.reset(seed=sid, options={"scenario_id": sid})
    require(
        info["scenario_id"] == sid and info["opponent_id"] == ("direct", "dribbling")[sid % 2],
        "scenario binding",
    )
    header = dict(
        key=list(key),
        opponent=info["opponent_id"],
        scenario=asdict(env.scenario),
        steering=asdict(env.steering) if env.steering is not None else None,
        initial=state(env.state),
    )
    path = folder / ("-".join(map(str, key)) + ".jsonl")
    with path.open("x", buffering=1) as f:

        def write(obj):
            line = json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n"
            require(
                counters["trace_bytes"] + len(line.encode()) <= limits["trace_bytes"],
                "trace storage ceiling",
            )
            f.write(line)
            counters["trace_bytes"] += len(line.encode())

        write(header)
        for i in range(160):
            require(counters["steps"] < limits["transitions"], "transition ceiling")
            old = env.state
            submitted, witness = controller(obs, i)
            effective = bounded_action(submitted)
            planned, _ = keeper_motion(old, effective, env.config, env.config.dt)
            obs, _, term, trunc, info = env.step(submitted)
            counters["steps"] += 1
            require(
                not trunc and info["steps"] == i + 1 and info["scenario_id"] == sid,
                "step binding or truncation",
            )
            frac = float(info.get("event_fraction", 1.0))
            check_geometry(old, env.state, env.config, planned, frac, info["outcome"])
            if info["outcome"] in ("save", "interception"):
                require(
                    info["keeper_distance"] <= env.config.reach + 1e-7, "terminal contact geometry"
                )
            write(
                dict(
                    step=i + 1,
                    before=state(old),
                    after=state(env.state),
                    fraction=frac,
                    outcome=info["outcome"],
                    submitted=submitted.tolist(),
                    effective=effective.tolist(),
                    planned_keeper=planned.tolist(),
                    **witness,
                )
            )
            if term:
                break
        else:
            raise ValueError("episode horizon")
    with path.open() as f:
        saved = json.loads(next(f))
        rows = [json.loads(line) for line in f]
    require(
        saved == header and rows[0]["before"] == header["initial"] and len(rows) == info["steps"],
        "trace readback",
    )
    if noise is not None:
        eta, eps = noise
        np.testing.assert_array_equal([r["eta"] for r in rows], eta[: len(rows)])
        np.testing.assert_array_equal([r["epsilon"] for r in rows], eps[: len(rows)])
    result, ball_path = summarize(rows, env.config)
    return result | dict(trace_sha256=digest(path)), ball_path, header


def run_plan(folder, reg, envs, policies, counters):
    starts = range(*reg["physical_ids"])
    seeds = reg["fixture_seeds"]
    limits = reg["limits"]
    initial = {s: fingerprint(p) for s, p in policies.items()}
    require(
        set(policies) == set(seeds) and len(set(initial.values())) == len(seeds),
        "fixture identities",
    )
    dump(folder / "fixtures.json", initial)
    for seed, policy in policies.items():
        with (folder / f"fixture-{seed}.pt").open("xb") as f:
            torch.save(policy.state_dict(), f)
    records = []
    refs = {}
    rush = positioning_keeper(envs[0].config, "rush")
    for sid in starts:
        env = envs[sid % 2]
        result, path, header = play(
            env, sid, lambda obs, i: (rush(obs), {}), folder, (sid, "rush"), counters, limits
        )
        ref = opportunity(result, path)
        refs[sid] = dict(summary=result, reference=ref)
        for seed in seeds:
            policy = policies[seed]
            for rep in range(reg["replicates"]):
                eta = noise_path(reg["noise_master"], seed, sid, rep, 160)
                for law, rho in (("white", 0.0), ("ar1", reg["rho"])):
                    eps = innovations(eta, rho)

                    def controller(obs, i):
                        submitted, w = action(policy, obs, eps[i])
                        return submitted, w | dict(eta=eta[i].tolist(), epsilon=eps[i].tolist())

                    key = (sid, seed, rep, law)
                    summary, _, start = play(
                        env, sid, controller, folder, key, counters, limits, (eta, eps)
                    )
                    require(
                        all(
                            header[k] == start[k]
                            for k in ("scenario", "steering", "initial", "opponent")
                        ),
                        "unpaired start",
                    )
                    require(
                        not summary["interception"] or ref["classification"] != "impossible",
                        "R1 contradiction",
                    )
                    require(fingerprint(policy) == initial[seed], "policy mutation")
                    records.append(
                        dict(sid=sid, seed=seed, rep=rep, law=law, reference=ref, **summary)
                    )
    require(
        counters["encounters"] == limits["encounters"]
        and counters["steps"]
        == sum(r["steps"] for r in records) + sum(r["summary"]["steps"] for r in refs.values()),
        "final census",
    )
    for key, report in [((r["sid"], r["seed"], r["rep"], r["law"]), r) for r in records] + [
        ((sid, "rush"), v["summary"]) for sid, v in refs.items()
    ]:
        path = folder / ("-".join(map(str, key)) + ".jsonl")
        require(digest(path) == report["trace_sha256"], "final trace identity")
    dump(folder / "encounters.json", records)
    dump(folder / "references.json", refs)
    dump(
        folder / "analysis.json",
        analyze(records, starts, seeds, reg["replicates"], reg, draws=reg["bootstrap_draws"]),
    )
    return initial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--verify-only",
        action="store_true",
        help="verify registration and pinned dependencies without encounters",
    )
    mode.add_argument("--released-registration", help="owner-released SHA-256 of registration.json")
    args = parser.parse_args()
    path = HERE / "registration.json"
    seal = digest(path)
    require(sys.flags.isolated and __debug__, "use the pinned interpreter with -IB")
    require(args.verify_only or seal == args.released_registration, "release seal mismatch")
    reg = json.loads(path.read_bytes())
    for name, h in reg["files"].items():
        require(digest(ROOT / name) == h, name)
        if name.startswith("src/football_rl/"):
            module = name[4:-3].replace("/", ".").removesuffix(".__init__")
            require(
                Path(find_spec(module).origin).resolve() == ROOT / name, "import origin " + module
            )
    for name, h in reg["installed_modules"].items():
        require(digest(Path(find_spec(name).origin)) == h, name)
    require(
        sys.version_info[:3] == (3, 11, 4)
        and all(version(k) == v for k, v in reg["versions"].items()),
        "runtime",
    )
    if args.verify_only:
        print(
            json.dumps(
                dict(
                    registration_sha256=seal,
                    verified_files=len(reg["files"]),
                    verified_modules=len(reg["installed_modules"]),
                    encounters=0,
                    updates=0,
                )
            )
        )
        return
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    folder = ROOT / "artifacts/c3-exploration-v1"
    require(shutil.disk_usage(ROOT).free >= reg["limits"]["free_bytes"], "available storage")
    folder.mkdir(parents=True, exist_ok=False)
    counters = dict(encounters=0, steps=0, trace_bytes=0)
    started = time.monotonic()

    def timeout(*_):
        raise TimeoutError("C3 wall-clock ceiling")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(reg["limits"]["seconds"])
    try:
        dump(
            folder / "launch.json",
            dict(registration_sha256=digest(path), argv=sys.argv, python=sys.executable),
        )
        cfg = json.loads((ROOT / "configs/m3_official.json").read_bytes())
        envs = [
            FootballEnv(PitchConfig(**cfg["pitch"]), opponent=k) for k in ("direct", "dribbling")
        ]
        policies = {s: fixture(s, envs[0], cfg["sac"]) for s in reg["fixture_seeds"]}
        with torch.inference_mode():
            run_plan(folder, reg, envs, policies, counters)
        dump(
            folder / "complete.json",
            dict(**counters, elapsed_s=time.monotonic() - started, updates=0),
        )
    except BaseException as exc:
        dump(
            folder / "stopped.json",
            dict(**counters, elapsed_s=time.monotonic() - started, reason=repr(exc)),
        )
        raise
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    main()
