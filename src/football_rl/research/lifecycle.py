"""One-shot execution and saved-file readback for registered, trusted study drivers."""

from contextlib import contextmanager
from copy import deepcopy
from tempfile import NamedTemporaryFile
from weakref import WeakKeyDictionary
from hashlib import sha256
import numpy as np
from importlib.metadata import version
import json
import os
import tomllib

import gymnasium as gym
from pathlib import Path
import platform
import sqlite3
import shutil
import subprocess
import sys
from time import monotonic, process_time

from .variants import Variant, make_env
from .protocol import (
    Plan,
    canonical,
    digest,
    fields,
    file_digest,
    integer,
    safe_path,
)


def write_new(path, data):
    payload = canonical(data)
    with NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as f:
        temporary = Path(f.name)
        try:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.link(
                temporary, path
            )  # Publish complete bytes, exclusively, on one filesystem.
        finally:
            temporary.unlink(missing_ok=True)


def authorize(plan, release, expected_release_sha256):
    """expected_release_sha256 must come independently from the owner's release."""
    fields(
        release,
        ("schema", "study", "plan_sha256", "allocation_review", "owner_reference"),
    )
    if (
        digest(canonical(release)) != expected_release_sha256
        or release["schema"] != "football-release/v1"
        or release["study"] != plan.spec["study"]
        or release["plan_sha256"] != plan.seal
        or not release["owner_reference"].strip()
        or release["allocation_review"] not in plan.spec["inputs"]
    ):
        raise ValueError(
            "Release does not match independently supplied owner digest and plan"
        )


def verify_inputs(plan, checkout):
    checkout = Path(checkout)
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=checkout, text=True
    ).strip()
    if head != plan.spec["source_commit"]:
        raise ValueError("Unexpected source checkout")
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=checkout, check=True)
    if plan.spec["kind"] == "study":
        package = checkout.resolve() / "src/football_rl"
        if not Path(__file__).resolve().is_relative_to(package):
            raise ValueError(
                "Research package must be imported from the sealed checkout"
            )
        extras = subprocess.check_output(
            [
                "git",
                "ls-files",
                "--others",
                "--exclude-standard",
                "--",
                "src",
                "configs",
            ],
            cwd=checkout,
        )
        if extras:
            raise ValueError("Untracked modules or config in sealed checkout")
        dependencies = tomllib.loads((checkout / "pyproject.toml").read_text())[
            "project"
        ]["dependencies"]
        for entry in dependencies:
            name, expected = entry.split("==")
            if version(name).split("+")[0] != expected:
                raise ValueError(f"Dependency differs from source pin: {name}")
    for name, expected in plan.spec["inputs"].items():
        if file_digest(safe_path(checkout, name)) != expected:
            raise ValueError(f"Input digest mismatch: {name}")


def reservations(spec):
    for name, block in spec["allocations"].items():
        yield name, block["start"], block["stop"]
    for name, value in spec["streams"].items():
        yield name, value, value + 1


def claim(root, plan, review):
    """Serialize independent workers sharing this artifact root. Retain every debit."""
    fields(review, ("excluded", "coverage", "private_unknowns"))
    if (
        not isinstance(review["coverage"], str)
        or not review["coverage"].strip()
        or not isinstance(review["private_unknowns"], str)
        or not review["private_unknowns"].strip()
    ):
        raise ValueError("Describe reservation coverage and private unknowns")
    requested = list(reservations(plan.spec))
    for lo, hi in review["excluded"]:
        integer(lo)
        integer(hi, lo + 1)
        if any(max(lo, start) < min(hi, stop) for _, start, stop in requested):
            raise ValueError("Collision with reviewed reservations")
    db = sqlite3.connect(root / "reservations.sqlite3")
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "CREATE TABLE IF NOT EXISTS studies (study TEXT PRIMARY KEY, seal TEXT)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS ranges (study TEXT, name TEXT, lo INTEGER, hi INTEGER)"
            )
            study = plan.spec["study"]
            if db.execute("SELECT 1 FROM studies WHERE study=?", (study,)).fetchone():
                raise FileExistsError(f"Study already claimed: {study}")
            for _, lo, hi in requested:
                if db.execute(
                    "SELECT 1 FROM ranges WHERE lo < ? AND hi > ?", (hi, lo)
                ).fetchone():
                    raise ValueError("Collision with a prior claim in this root")
            db.execute("INSERT INTO studies VALUES (?, ?)", (study, plan.seal))
            db.executemany(
                "INSERT INTO ranges VALUES (?, ?, ?, ?)",
                [(study, *span) for span in requested],
            )
    finally:
        db.close()


class Execution:
    """A trusted driver reserves capacity before work and confirms actual usage afterward."""

    def __init__(self, plan, folder):
        self.folder = folder
        self._spec = plan.spec
        self.started = monotonic()
        self.cpu = process_time()
        self.actual = dict.fromkeys(self._spec["limits"], 0)
        self._snapshots = WeakKeyDictionary()
        self.per_cell = {name: self.actual.copy() for name in self._spec["cells"]}
        self.pending = None
        self.failed = False
        self.closed = False
        self.journal = folder / "usage.jsonl"
        self.journal.touch(exist_ok=False)
        self.outputs = folder / "outputs"
        self.outputs.mkdir()

    def record(self, entry):
        with self.journal.open("ab") as stream:
            stream.write(canonical(entry) + b"\n")

    def check_resources(self):
        if self.closed:
            raise RuntimeError("Closed execution")
        if monotonic() - self.started > self._spec["wall_seconds"]:
            raise TimeoutError("Study wall ceiling reached")
        if shutil.disk_usage(self.folder).free < self._spec["min_free_bytes"]:
            raise OSError("Study disk reserve unavailable")

    @contextmanager
    def debit(self, cell, *, branch=None, **counts):
        self.check_resources()
        if (
            self.failed
            or self.pending is not None
            or cell not in self.per_cell
            or not counts
        ):
            raise ValueError("Invalid or interrupted accounting operation")
        for k, n in counts.items():
            integer(n)
            if (
                k not in self.actual
                or self.actual[k] + n > self._spec["limits"][k]
                or self.per_cell[cell][k] + n > self._spec["cells"][cell]["limits"][k]
            ):
                raise ValueError(f"Invalid or exhausted budget: {k}")
        self.pending = {"cell": cell, "counts": counts}
        if branch is not None:
            self.pending["branch"] = branch
        self.record(dict(event="begin", **self.pending))
        start = monotonic()
        try:
            yield
        except BaseException:
            self.failed = True
            raise
        else:
            self.record(
                dict(event="completed", seconds=monotonic() - start, **self.pending)
            )
            for k, n in counts.items():
                self.actual[k] += n
                self.per_cell[cell][k] += n
            self.pending = None
            self.check_resources()

    def final_factory(self, cell, *, version, assignments, phase):
        """Manufactured F1 join only. Real grants require a separate owner release."""
        from .final_env import make_env as final_make_env
        from .final_join import counted_factory

        if self._spec["kind"] != "fixture" or cell not in self.per_cell:
            raise ValueError("F1B permits only a bound fixture cell")
        return counted_factory(
            self,
            cell,
            factory=final_make_env,
            version=version,
            assignments=assignments,
            phase=phase,
        )

    def environment(self, cell, allocation):
        """Build a bank-bound adapter. Only explicitly registered physical IDs may reset."""
        if allocation not in self._spec["cells"][cell]["allocations"]:
            raise ValueError("Unassigned allocation")
        block = self._spec["allocations"][allocation]
        variant = Variant(**self._spec["cells"][cell]["variant"])
        return CountedEnv(
            self,
            cell,
            block["phase"],
            make_env(variant, scenario_ids=range(block["start"], block["stop"])),
        )


class Snapshot:
    """Opaque, in-process capability. Only its issuing execution can resolve it."""

    __slots__ = ("__weakref__",)


class CountedEnv(gym.Wrapper):
    """Gymnasium adapter requiring an explicit assigned ID at each reset."""

    def __init__(self, run, cell, phase, env):
        super().__init__(env)
        self.run, self.cell, self.phase = run, cell, phase
        self.allocated_ids = env.scenario_ids
        self.possession_prefix = sha256()

    def snapshot(self):
        self.run.check_resources()
        if self.env.state is None or self.run.pending or self.run.failed:
            raise ValueError("Snapshot requires a confirmed observation")
        # Gym creates these generators lazily. Resolve them here so the live and
        # copied spaces cannot independently seed themselves after the fork.
        for owner in (self.env, self.env.action_space, self.env.observation_space):
            _ = owner.np_random
        token = Snapshot()
        self.run._snapshots[token] = (
            deepcopy(self.env),
            self.possession_prefix.copy(),
            deepcopy(self.last_info),
            self.cell,
            self.phase,
        )
        return token

    def restore(self, token):
        if type(token) is not Snapshot or token not in self.run._snapshots:
            raise ValueError("Unknown snapshot or different execution")
        source, prefix, info, origin, phase = self.run._snapshots[token]
        if (
            source.variant != self.env.variant
            or phase != self.phase
            or source.scenario_id not in self.env.scenario_ids
            or canonical(vars(source.config)) != canonical(vars(self.env.config))
            or source.contact_enabled != self.env.contact_enabled
        ):
            raise ValueError("Incompatible snapshot")
        branch = dict(
            origin_cell=origin,
            scenario_id=source.scenario_id,
            step=source.state.steps,
            prefix=prefix.hexdigest(),
        )
        with self.run.debit(self.cell, branch=branch, branch_restores=1):
            self.env = deepcopy(source)
            # Keep the receiving cell's allocation even when the ranges overlap.
            self.env.scenario_ids = self.allocated_ids
            self.possession_prefix = prefix.copy()
            self.last_info = deepcopy(info)
            return self.env._observation(), deepcopy(info)

    def reset(self, *, seed=None, options=None):
        scenario_id = (options or {}).get("scenario_id")
        if type(scenario_id) is not int or scenario_id not in self.env.scenario_ids:
            raise ValueError("Unassigned physical ID")
        with self.run.debit(self.cell, **self._count("resets")):
            result = self.env.reset(seed=seed, options=options)
            self.last_info = deepcopy(result[-1])
            self.possession_prefix = sha256()
            return result

    def step(self, action):
        with self.run.debit(self.cell, **self._count("steps")):
            before = self.env.state
            observation = (
                self.env._observation()
                if before is not None and not before.shot
                else None
            )
            result = self.env.step(action)
            self.last_info = deepcopy(result[-1])
            if observation is not None:
                # R3 prefix through the submitted action on the release frame.
                for vector in (
                    before.attacker,
                    before.attacker_v,
                    before.keeper,
                    before.keeper_v,
                    before.ball,
                    before.ball_v,
                    before.time,
                ):
                    self.possession_prefix.update(
                        np.asarray(vector, dtype="<f8").tobytes()
                    )
                self.possession_prefix.update(
                    np.asarray(observation, dtype="<f4").tobytes()
                )
                self.possession_prefix.update(np.asarray(action, dtype="<f8").tobytes())
            return result

    def _count(self, operation):
        return {self.phase + "_" + operation: 1}


@contextmanager
def execute(plan, release, expected_release_sha256, checkout, artifact_root):
    """Caller supplies trusted code, an exclusive shared root and an external watchdog."""
    authorize(plan, release, expected_release_sha256)
    verify_inputs(plan, checkout)
    root = Path(artifact_root)
    if (
        not root.parent.is_dir()
        or root.is_symlink()
        or (root.exists() and not root.is_dir())
    ):
        raise ValueError("Expected an existing artifact parent and a directory root")
    if (
        shutil.disk_usage(root if root.exists() else root.parent).free
        < plan.spec["min_free_bytes"]
    ):
        raise OSError("Insufficient disk before namespace claim")
    root.mkdir(exist_ok=True)
    review_path = release["allocation_review"]
    review_bytes = safe_path(checkout, review_path).read_bytes()
    if digest(review_bytes) != plan.spec["inputs"][review_path]:
        raise ValueError("Allocation review differs from the sealed input")
    review = json.loads(review_bytes)
    claim(root, plan, review)
    folder = root / plan.spec["study"]
    run = None
    owned = False
    try:
        folder.mkdir()
        owned = True
        write_new(folder / "plan.json", plan.spec)
        write_new(folder / "release.json", release)
        run = Execution(plan, folder)
        run.check_resources()
        yield run
        if run.failed or run.pending is not None:
            raise ValueError("Unresolved operation")
        artifacts = inventory(run.outputs)
        run.check_resources()
        receipt = dict(
            schema="football-readback/v1",
            plan_sha256=plan.seal,
            release_sha256=expected_release_sha256,
            actual=run.actual,
            per_cell=run.per_cell,
            artifacts=artifacts,
            usage_sha256=file_digest(run.journal),
            wall_seconds=monotonic() - run.started,
            process_cpu_seconds=process_time() - run.cpu,
            platform=platform.platform(),
            python=sys.version,
            numerical_threads={
                key: os.environ.get(key)
                for key in (
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS",
                )
            },
            dependencies={
                p: version(p)
                for p in ("numpy", "gymnasium", "torch", "stable-baselines3")
            },
        )
        write_new(folder / "complete.json", receipt)
    except BaseException as error:
        write_new(
            (
                (folder / "failure.json")
                if owned
                else (root / (plan.spec["study"] + ".failure.json"))
            ),
            dict(
                error=type(error).__name__,
                message=str(error),
                actual=run.actual if run else {},
                pending=run.pending if run else None,
                stage="execution" if run else "initialization",
                plan_sha256=plan.seal,
            ),
        )
        raise
    finally:
        if run is not None:
            run.closed = True


def inventory(root):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Missing artifact directory or symbolic link")
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Symbolic link in artifact directory")
        if path.is_file():
            files[path.relative_to(root).as_posix()] = dict(
                bytes=path.stat().st_size, sha256=file_digest(path)
            )
    return files


def readback(folder, expected_receipt_sha256, expected_release_sha256):
    folder = Path(folder)
    if (folder / "failure.json").exists():
        raise ValueError("Failed attempt")
    plan = Plan((folder / "plan.json").read_bytes())
    release = json.loads((folder / "release.json").read_bytes())
    authorize(plan, release, expected_release_sha256)
    data = (folder / "complete.json").read_bytes()
    if digest(data) != expected_receipt_sha256:
        raise ValueError("Completion receipt digest mismatch")
    receipt = json.loads(data)
    required = (
        "schema",
        "plan_sha256",
        "release_sha256",
        "actual",
        "per_cell",
        "artifacts",
        "usage_sha256",
        "wall_seconds",
        "process_cpu_seconds",
        "platform",
        "python",
        "numerical_threads",
        "dependencies",
    )
    fields(receipt, required)
    if canonical(receipt) != data:
        raise ValueError("Incomplete or noncanonical completion")
    if (
        receipt["schema"] != "football-readback/v1"
        or receipt["plan_sha256"] != plan.seal
        or receipt["release_sha256"] != expected_release_sha256
        or receipt["artifacts"] != inventory(folder / "outputs")
        or receipt["usage_sha256"] != file_digest(folder / "usage.jsonl")
    ):
        raise ValueError("Artifact or provenance mismatch")
    # Reconcile independent begin/completed pairs against the retained counters.
    observed = {
        cell: dict.fromkeys(plan.spec["limits"], 0) for cell in plan.spec["cells"]
    }
    pending = None
    with (folder / "usage.jsonl").open("rb") as stream:
        for line in stream:
            record = json.loads(line)
            if canonical(record) + b"\n" != line:
                raise ValueError("Incomplete or noncanonical journal entry")
            op = (record["cell"], record["counts"], record.get("branch"))
            if record["event"] == "begin" and pending is None:
                pending = op
            elif record["event"] == "completed" and pending == op:
                for key, count in op[1].items():
                    integer(count)
                    observed[op[0]][key] += count
                pending = None
            else:
                raise ValueError("Unpaired accounting entry")
    if pending is not None or observed != receipt["per_cell"]:
        raise ValueError("Journal and per-cell accounting disagree")
    fields(receipt["actual"], plan.spec["limits"])
    fields(receipt["per_cell"], plan.spec["cells"])
    for cell, counts in receipt["per_cell"].items():
        fields(counts, plan.spec["limits"])
        for key, value in counts.items():
            integer(value)
            if value > plan.spec["cells"][cell]["limits"][key]:
                raise ValueError("Cell budget exceeded")
    for k, n in receipt["actual"].items():
        integer(n)
        if n > plan.spec["limits"][k] or n != sum(
            c[k] for c in receipt["per_cell"].values()
        ):
            raise ValueError("Inconsistent usage")
    return receipt
