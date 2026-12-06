"""One registered R6 foreground worker. Sole empirical R5b entry point."""

import json
import os
import sys
import time
from contextlib import ExitStack
from unittest.mock import patch
from core import *
from fit import fit, check_controls
from readback import summarize, read_journal
from football_rl.env import FootballEnv, Scenario


def validate_source(cfg):
    receipt = json.loads((RES / "registration.json").read_bytes())
    for path, digest in receipt["files"].items():
        require(file_hash(ROOT / path) == digest, "source " + path)
    require(
        file_hash(ROOT / "results/r5a/frozen.json") == receipt["r5a_pair"],
        "dataset receipt",
    )
    return receipt


def initialize(specs):
    actors = {}
    critics = {}
    for s in specs:
        m = model_for(s)
        actor = ol.tensor_hash(m.actor)
        require(actors.setdefault(s["actor"], actor) == actor, "init actor pairing")
        if s["method"] == "iql":
            critic = ol.tensor_hash(m.critics)
            require(
                critics.setdefault(s["critic"], critic) == critic
                and ol.tensor_hash(m.targets) == critic,
                "init critic pairing",
            )
    require(
        len(set(actors.values())) == 6 and len(set(critics.values())) == 3,
        "seed collision",
    )
    return dict(actor=actors, critic=critics)


def evaluate(specs, cfg, reports):
    with torch.inference_mode(), (OUT / "assessment.jsonl").open("x", buffering=1) as f:
        for s, r in zip(specs, reports, strict=True):
            path = OUT / s["id"] / "checkpoint.pt"
            require(file_hash(path) == r["sha"], "frozen endpoint")
            m = model_for(s)
            state = torch.load(path, map_location="cpu", weights_only=True)
            m.load_state_dict(state["state"])
            for k, opt in state["optimizers"].items():
                require(
                    {int(v["step"]) for v in opt["state"].values()} == {5000},
                    "Adam readback " + k,
                )
            m.eval()

            def policy(obs):
                return m.actor(torch.from_numpy(obs)).numpy()

            for bank in ("iid", "adaptive"):
                for sid in range(*cfg["physical_ids"][bank]):
                    o = (
                        "adaptive"
                        if bank == "adaptive"
                        else pool.TRAIN_OPPONENTS[sid % 2]
                    )
                    print(json.dumps([s["id"], sid]), file=f)
                    env = envs[o]
                    for row in pool.episode(env, sid, o, policy):
                        pass
                    print(
                        json.dumps(
                            dict(
                                cell=s["id"],
                                sid=sid,
                                steps=row["step"] + 1,
                                outcome=pool.OUTCOMES[row["outcome"]],
                            )
                        ),
                        file=f,
                    )
            require(ol.tensor_hash(m) == r["model"], "evaluation isolation")


def main():
    global envs
    require(sys.argv[1:] == ["--registered-r5b"], "explicit registered launch")
    require(
        torch.get_num_threads() == torch.get_num_interop_threads() == 1,
        "single CPU thread",
    )
    cfg = json.loads((RES / "config.json").read_bytes())
    reg = validate_source(cfg)
    specs = design(cfg["rng_domains"]["actor"][0])
    require(
        specs == json.loads((RES / "allowlist.json").read_bytes()), "cell allowlist"
    )
    t0 = time.monotonic()
    OUT.mkdir(exist_ok=False)
    write_json(
        OUT / "entry.json",
        dict(start=time.time(), registration=file_hash(RES / "registration.json")),
    )
    reports = []
    counters = {}
    with ExitStack() as stack:
        for cls, attrs in [
            (FootballEnv, ("__init__", "reset", "step")),
            (Scenario, ("from_id",)),
        ]:
            for a in attrs:

                def deny(*args, key=cls.__name__ + "." + a, **kw):
                    counters[key] += 1
                    raise RuntimeError(key)

                counters[cls.__name__ + "." + a] = 0
                stack.enter_context(patch.object(cls, a, deny))
        init = initialize(specs)
        write_json(OUT / "initialization.json", init)
        for arm in ARMS:
            if (
                arm in ("episode", "cross")
                and time.monotonic() - t0 > cfg["latest_arm_entry"][arm]
            ):
                break
            d = inputs()
            gate = coverage_gate(d)
            write_json(OUT / (arm + "-gate.json"), gate[arm])
            arm_reports = []
            for s in [s for s in specs if s["arm"] == arm]:
                report = fit(s, d)
                require(
                    report["initial_actor"] == init["actor"][s["actor"]],
                    "actor identity",
                )
                if s["method"] == "iql":
                    require(
                        report["initial_critics"] == init["critic"][s["critic"]],
                        "critic identity",
                    )
                reports.append(report)
                print("Completed fit", s["id"], flush=True)
            check_controls(reports)
        require(not any(counters.values()), "offline interaction")
    selected = specs[: len(reports)]
    write_json(OUT / "fitset.json", dict(fits=reports, guards=counters))
    envs = {
        o: FootballEnv(config=pool.pitch(), opponent=o)
        for o in (*pool.TRAIN_OPPONENTS, "adaptive")
    }
    evaluate(selected, cfg, reports)
    for env in envs.values():
        env.close()
    records = list(read_journal(OUT / "assessment.jsonl"))
    analysis = summarize(selected, records, cfg)
    write_json(OUT / "results.json", analysis)
    write_json(
        OUT / "receipt.json",
        dict(
            fits=len(reports),
            native_draws=sum(r["native_rows"] for r in reports),
            actor_extra=sum(r["extra_rows"] for r in reports),
            eval_encounters=len(records),
            eval_steps=sum(r["steps"] for r in records),
            missing=[s["id"] for s in specs[len(reports) :]],
            elapsed=time.monotonic() - t0,
            files={
                p.relative_to(OUT).as_posix(): file_hash(p)
                for p in sorted(OUT.rglob("*"))
                if p.is_file()
            },
        ),
    )


if __name__ == "__main__":
    main()
