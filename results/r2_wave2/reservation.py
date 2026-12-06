"""Build reproducible R7 proposals and checkpoint custody maps; has no registration or execution authority."""

from pathlib import Path
import hashlib
import json
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BANK = ROOT.parent / "coordination/wave2/reservations/holds"
DEST = ROOT.parent / "coordination/wave2/scheduler/inbox"


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def make(job):
    hold = json.loads((BANK / (job + ".json")).read_bytes())
    config = "ppo_plan.json" if job == "r2-ppo" else job + ".json"
    cfg = json.loads((HERE / config).read_bytes())
    custody = {}
    if job == "r2-ppo":
        cells = {
            f"{p['seed']}-{arm}": dict(
                train_steps=40960,
                train_resets=40961,
                eval_steps=99200,
                eval_resets=620,
                rollouts=20,
                joint_adam=1600,
                native_rows=409600,
                supervised_updates=2000 * int(arm == "demo"),
                supervised_rows=256000 * int(arm == "demo"),
            )
            for p in cfg["pairs"]
            for arm in ("demo", "control")
        }
        policy_rng = "Pair initial, reset, native online RNG by pair index; separate fit and bootstrap streams."
    elif job == "r2-prefit":
        cells = {
            seed: dict(eval_resets=448, eval_steps=71680, updates=0)
            for seed in cfg["actors"]
        }
        custody = {
            seed: str(HERE / "prefit_actors" / (seed + ".pt")) for seed in cfg["actors"]
        }
        policy_rng = "Stationary independent two-dimensional Gaussian innovations, common by start and replicate across seeds and scales; mean deployment deterministic."
    else:
        cells = {
            f"{opp}-{role}": dict(
                eval_resets=64 if role == "prefix" else 0,
                eval_steps=10240 if role == "prefix" else 61440,
                branch_restores=0 if role == "prefix" else 384,
                updates=0,
            )
            for opp in ["direct", "dribbling"]
            for role in ["prefix", *cfg["actors"]]
        }
        policy_rng = "Independent standard Gaussian future innovations by physical ID and repeat; paired across first commands and seed panels. Native frozen-temperature policies continue from decision one."
        custody = {
            s: str(
                ROOT.parent
                / f"football-1v1-rl/artifacts/m3-official-v1/official-01/sac-s{s}/m3-official-v1-sac-official-s{s}.zip"
            )
            for s in cfg["actors"]
        }
    allow = HERE / (job + ".allowlist.json")
    files = {
        p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
        for p in json.loads(allow.read_text()) + [str(allow.relative_to(ROOT))]
    }
    result = dict(
        schema="football-wave2-reservation/v1",
        status="registered",
        job=job,
        checkout=ROOT.name,
        source_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        registration=str((HERE / "MECHANICS.md").relative_to(ROOT)),
        config=str((HERE / config).relative_to(ROOT)),
        runner=str((HERE / "execute.py").relative_to(ROOT)),
        allowlist=str(allow.relative_to(ROOT)),
        files=files,
        checkpoints=cfg.get("actors", {}),
        physical_ids=hold["physical_ids"],
        rng_domains=hold["rng_domains"],
        policy_rng=policy_rng,
        shot_rng="Frozen baseline, deterministic given physical scenario and opponent rule.",
        pairing=dict(
            physical="All treatment comparisons share exact physical IDs and opponent strata.",
            policy=policy_rng,
        ),
        cells=cells,
        cap_s=hold["cap_s"],
        threads=1,
        min_ram_bytes=2**30,
        min_disk_bytes=2**30,
        receipt_path=f"artifacts/wave2-{job}/receipt.json",
    )
    dump(DEST / (job + ".proposal.json"), result)
    dump(DEST / (job + ".custody.json"), custody)


if __name__ == "__main__":
    make(sys.argv[1])
