"""Read-only native custody and manufactured passing/failing receipt checks."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

SOURCE = "a109dde447affe57011562c3dc05c3c6fe88ed00"
SEAL = "16e87e03db5c3d819a83f275432ee41cf9a1948bc70310084361de918ff83128"
ROOT = Path.cwd().resolve()
HERE = ROOT / "results/r2_wave2/auxiliary"
sys.path[:0] = [str(HERE), str(ROOT / "src")]


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root)


def sha(b):
    return sha256(b).hexdigest()


def check_source(root, pin, paths):
    assert git(root, "rev-parse", "HEAD").decode().strip() == pin
    assert not git(root, "status", "--porcelain", "--untracked-files=no")
    for rel, expected in paths.items():
        assert (
            sha((root / rel).read_bytes())
            == expected
            == sha(git(root, "show", f"{pin}:{rel}"))
        )


def main():
    import runner
    import numpy as np
    import torch

    reg, prior, demo = runner.inputs(SEAL)
    assert (
        runner.ROOT == ROOT and not runner.ART.exists() and not runner.ART.is_symlink()
    )
    check_source(
        ROOT,
        SOURCE,
        {str((HERE / p).relative_to(ROOT)): v for p, v in reg["sources"].items()},
    )
    check_source(runner.PRIOR, runner.PIN, reg["prior_files"])
    runtime = json.loads(
        (runner.PRIOR / "results/m3_failure_modes/gate_d1/runtime.json").read_bytes()
    )
    from importlib.util import find_spec

    origins = {k: find_spec(k).origin for k in runtime["modules"]}
    assert (
        sha(prior.parent.DATA.read_bytes())
        == reg["prior_files"]["results/m4_dataset/transitions.npz"]
    )
    assert [x.shape for x in demo] == [(5194, 14), (5194, 2)]
    import loss

    assert Path(loss.__file__) == HERE / "loss.py"
    assert Path(prior.__file__) == runner.PRIOR / "results/r2/experiment.py"
    # The fixture builds closed ledgers with all cells/checkpoints and calls the actual reconcile.
    import test_auxiliary as fixture

    with TemporaryDirectory() as tmp:
        raw = Path(tmp)
        fixture.test_whole_receipt_serializes(raw)
        rc = runner.read(raw / "fixture-complete.json")
        assert rc["passes"] is True and all(
            type(v) is bool for v in rc["screen"].values()
        )
        # The registered writer is intentionally strict. Compare the exclusive-create behavior on a duplicate.
        before = (raw / "fixture-complete.json").read_bytes()
        try:
            runner.save(raw / "fixture-complete.json", rc)
        except FileExistsError:
            pass
        else:
            raise AssertionError("Existing receipt overwritten")
        assert before == (raw / "fixture-complete.json").read_bytes()

        bank = {k: [0, 4] for k in ("fresh", "adaptive", "diagnostic")}
        fake = dict(
            reg,
            pairs=[dict(seed=i) for i in range(3)],
            banks=bank,
            max_eval_steps=1000,
            exact_totals=dict(online_steps=614400, eval_encounters=168),
        )
        for i in range(3):
            cell = raw / str(i) / "auxiliary"
            path = cell / "102400-fresh.jsonl"
            rows = [json.loads(line) for line in path.read_bytes().splitlines()]
            for r in rows:
                r[2] = "goal"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            ledgers = {}
            for step in runner.STEPS:
                for b in bank if step == 102400 else ["diagnostic"]:
                    ledgers[b, step] = [
                        json.loads(line)[:3]
                        for line in (cell / f"{step}-{b}.jsonl")
                        .read_bytes()
                        .splitlines()
                    ]
            report = runner.read(cell / "report.json")
            report.update(prior.cell_report(ledgers, bank))
            (cell / "report.json").write_text(json.dumps(report))
        rc = runner.reconcile(raw, fake, prior)
        assert rc["passes"] is False and rc["screen"] == dict(
            mean_interception=False, positive_pairs=False, prevention=True
        )
        assert (
            all(type(v) is bool for v in rc["screen"].values())
            and type(rc["passes"]) is bool
        )
        runner.save(raw / "failed-screen.json", rc)
        assert runner.read(raw / "failed-screen.json") == rc
    assert not runner.ART.exists()
    print(
        json.dumps(
            dict(
                source=SOURCE,
                seal=SEAL,
                prior=runner.PIN,
                prior_files=len(reg["prior_files"]),
                native_sources=reg["sources"],
                dataset_sha256=reg["prior_files"]["results/m4_dataset/transitions.npz"],
                eligible_rows=len(demo[0]),
                runtime=runtime["versions"],
                runtime_origins=origins,
                raw_numpy_boolean_json_safe=False,
                native_receipts_with_numpy_analysis_serialized=["pass", "fail"],
                exclusive_namespace_unused=True,
                existing_receipt_preserved=True,
                scientific_steps=0,
                scientific_updates=0,
                policy_checkpoint="Prospective paired native initialization and identical prefit",
                python=sys.version,
                torch=torch.__version__,
                numpy=np.__version__,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
