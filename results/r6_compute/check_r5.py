"""Run from a clean clone of the specified R5 revision. Inventory and negative tests only."""

from collections import Counter
from contextlib import ExitStack, redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import runpy
import subprocess
import sys
from unittest.mock import patch

root = Path.cwd()
sys.path.insert(0, str(root / "src"))
from football_rl import env, offline_collect_r5 as r5
from football_rl.offline_data import canonical, config, schedule

revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
assert (
    revision
    in {
        "de386144dc908126b4dc4c843a014fa232939698",
        "e1974b05d261f836daa9e90cd569a877d80359d9",
    }
    and r5.ROOT == root
)
assert (
    not (root / "artifacts").exists()
    and not (root / "results/m2_action_sandbox.zip").exists()
)


def clean():
    return subprocess.check_output(["git", "status", "--porcelain"]) == b""


assert clean()
calls = Counter()


def forbid(*args, **kwargs):
    calls["forbidden"] += 1
    raise AssertionError("environment or collection access")


def cli():
    with (
        patch.object(sys, "argv", ["offline_collect_r5", "inventory"]),
        redirect_stdout(io.StringIO()) as out,
    ):
        runpy.run_module("football_rl.offline_collect_r5", run_name="__main__")
    return out.getvalue().splitlines()


def reject(path, function, update):
    before = path.read_bytes()
    try:
        path.write_bytes(update(before))
        try:
            function()
        except ValueError as e:
            return str(e)
        raise AssertionError(f"tamper accepted: {path}")
    finally:
        path.write_bytes(before)


with ExitStack() as guards:
    for target, name in [
        (env.FootballEnv, "__init__"),
        (env.FootballEnv, "reset"),
        (env.FootballEnv, "step"),
        (env.Scenario, "from_id"),
        (r5, "collect"),
    ]:
        guards.enter_context(patch.object(target, name, forbid))
    stdout = cli()
    d = root / "results/m4_dataset"
    inv = json.loads((d / "inventory.json").read_bytes())
    assert len(set(inv["ids"])) == len(inv["ids"]) == 20366
    historical_plan = schedule(config(), inv["ids"])
    assert len(historical_plan) == 300 and canonical(historical_plan) == canonical(
        json.loads((d / "plan.json").read_bytes())
    )
    prefix = "results/m2_action_sandbox.zip/"
    members = {
        p[len(prefix) :]: v for p, v in inv["sources"].items() if p.startswith(prefix)
    }
    assert len(members) == 25
    for n, item in members.items():
        assert sha256((root / "results" / n).read_bytes()).hexdigest() == item["sha256"]
    rows = r5.allow_list()
    strata = Counter()
    per_start = {}
    for sid, behavior, parity, split, nested in rows:
        assert 1990100000 <= sid < 1990100600 and sid % 2 == parity
        design = per_start.setdefault(sid, [parity, split, nested, []])
        assert design[:3] == [parity, split, nested]
        design[3].append(behavior)
    for sid, (parity, split, nested, behaviors) in per_start.items():
        group = int(sid >= 1990100300)
        assert sorted(behaviors) == ([0] if group else [0, 1, 2, 3])
        strata[group, parity, split, nested] += 1
    for group in range(2):
        for parity in range(2):
            assert [
                strata[group, parity, s, n]
                for s, n in ((0, True), (0, False), (1, True), (1, False))
            ] == [24, 96, 6, 24]
    assert (
        len(rows) == 1500
        and sum(row[-1] for row in rows) == 300
        and len(per_start) == 600
    )
    assert not set(per_start).intersection(inv["ids"])

    def alter_assignment(raw):
        changed = json.loads(raw)
        changed[0][0] += 1
        return json.dumps(changed).encode()

    errors = {
        name: reject(path, fn, op)
        for name, path, fn, op in [
            (
                "expanded member",
                root / "results" / next(iter(members)),
                cli,
                lambda b: b + b"x",
            ),
            (
                "snapshot",
                root / "results/m4_preflight/excluded_ids.json.gz",
                cli,
                lambda b: b + b"x",
            ),
            ("inventory", d / "inventory.json", cli, lambda b: b + b" "),
            ("plan", d / "plan.json", cli, lambda b: b + b" "),
            ("assignment", r5.ALLOW, r5.allow_list, alter_assignment),
        ]
    }
assert not calls and clean()
print(
    json.dumps(
        dict(
            revision=revision,
            zip_present=False,
            artifact_directory_present=False,
            cli=stdout,
            members=25,
            excluded=20366,
            historical_plan_rows=300,
            assignments=1500,
            starts=600,
            nested_rows=300,
            nested_starts=120,
            allow_sha256=sha256(r5.ALLOW.read_bytes()).hexdigest(),
            tamper_rejections=errors,
            forbidden_calls=0,
            clean_exit=True,
        ),
        indent=2,
    )
)
