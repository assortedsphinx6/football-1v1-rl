"""Non-runnable exact pilot schedule projection and registered envelope checks."""

from pathlib import Path
import json
import numpy as np

from football_rl.research.protocol import canonical, digest, integer


def projection(proposal, host):
    spec = proposal["hosts"][host]
    physical, rng = spec["physical"], spec["rng"]
    schedules = {}
    for algorithm in ("ppo", "sac"):
        lo, hi = physical["train-" + algorithm]
        gen = np.random.Generator(np.random.PCG64(rng[algorithm + "/reset_order"][0]))
        ids = np.column_stack(
            [gen.permutation(np.arange(lo + k, hi, 2)) for k in (0, 1)]
        ).ravel()
        schedules[algorithm] = list(map(int, ids[:2049]))
    domains = {
        key: digest(canonical(["f1-pilot", host, key, span[0]]))
        for key, span in rng.items()
    }
    return dict(
        domains=domains,
        training=schedules,
        iid=list(range(*physical["iid"])),
        held=list(range(*physical["held-out"])),
    )


def check_issue(reg):
    """Single host-wide pilot issue; a changed proposal needs explicit code and review."""
    from .claims import require
    from .resources import schedule_check

    proposal = json.loads(Path(__file__).with_name("pilot-proposal.json").read_bytes())
    host = reg["host_id"]
    held = proposal["hosts"][host]
    exact = {**held["physical"], **held["rng"]}
    require(
        reg["namespace"] == exact and reg["physical_ids"] == held["physical"],
        "pilot namespace",
    )
    expected = projection(proposal, host)
    seen = set()
    for cell in reg["cells"].values():
        stage = cell["stage"]
        alg = cell.get("algorithm")
        version = cell["version"]
        require(
            version in ("v1", "v2")
            and cell["format"] == "r7-native"
            and not cell.get("fixture_clock_only"),
            "pilot native stage",
        )
        scope = {"training": alg, "offline": "offline", "assessment": "assessment"}[
            stage
        ]
        limits = cell["limits"]
        for value in limits.values():
            integer(value)
        require(
            cell["domains"]
            == {
                k.split("/")[1]: v
                for k, v in expected["domains"].items()
                if k.startswith(scope + "/")
            },
            "pilot RNG role binding",
        )
        key = (stage, alg if stage != "assessment" else cell["opponent"], version)
        require(key not in seen, "duplicate pilot cell")
        seen.add(key)
        ceilings = {}
        if stage == "training":
            require(alg in ("ppo", "sac"), "pilot learner")
            episodes = schedule_check(cell["schedule"], version, stage, cell["domains"])
            require(
                [e.physical_id for e in episodes] == expected["training"][alg],
                "pilot reset order",
            )
            ceilings.update(
                train_steps=2048,
                attempted_resets=2049,
                completed_episodes=2048,
                open_training_episodes=1,
                supervised_updates=8,
                supervised_rows=1024,
            )
            if alg == "ppo":
                ceilings["ppo_joint_updates"] = 80
            else:
                ceilings.update(
                    actor_updates=1536,
                    joint_critic_updates=1536,
                    temperature_updates=1536,
                    replay_rows=98304,
                )
        elif stage == "offline":
            require(
                alg in ("bc", "iql") and not cell["schedule"], "pilot offline learner"
            )
            ceilings.update(actor_updates=8, offline_rows=1024)
            if alg == "iql":
                ceilings.update(value_updates=8, joint_critic_updates=8)
        else:
            names = (
                ("direct", "dribbling", "adaptive")
                if version == "v1"
                else ("fixed_actual", "pressure_actual", "fixed_risk")
            )
            opponent = cell["opponent"]
            idx = names.index(opponent)
            ids = expected["iid"][idx::2] if idx < 2 else expected["held"]
            require(
                [e["physical_id"] for e in cell["schedule"]] == ids
                and all(e["opponent"] == opponent for e in cell["schedule"]),
                "pilot assessment starts",
            )
            ceilings.update(
                attempted_resets=16, completed_episodes=16, assessment_steps=2560
            )
        require(
            all(v <= ceilings.get(k, 0) for k, v in limits.items()),
            "pilot cell exceeds host envelope",
        )
    require(len(seen) == 14, "incomplete pilot issue")


if __name__ == "__main__":
    p = json.loads(Path(__file__).with_name("pilot-proposal.json").read_bytes())
    print(
        json.dumps(
            {host: digest(canonical(projection(p, host))) for host in p["hosts"]},
            indent=2,
        )
    )
