"""R6 single-authority scheduling primitive. Has no runner or scientific entry point.

Only the coordinator may open the central database on its local filesystem.
Hosts receive individually bound grants, never a writable replica of the database.
"""

from contextlib import contextmanager
from pathlib import Path
from datetime import datetime
import shutil
import json
import os
import sqlite3
import subprocess
import sys
import plistlib
import uuid
import time
import math

import psutil
from football_rl.research.benchmark import sha
from football_rl.research.lifecycle import write_new
from football_rl.research.protocol import integer, identifier, canonical, digest


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked_spans(groups):
    seen = []
    for role, span in groups.items():
        if not isinstance(span, list) or len(span) != 2:
            raise ValueError("invalid interval " + role)
        lo, hi = span
        integer(lo)
        integer(hi, lo + 1)
        require(
            all(hi <= a or lo >= b for a, b in seen),
            "within-registration interval overlap",
        )
        seen.append((lo, hi))
    require(seen, "empty namespace")
    return seen


def validate_pools(spec, load_parent):
    """New spans have exactly one registered owner. Reuse names its original role."""
    fresh = spec["namespace"]
    shared = spec.get("shared_pools", {})
    require(not (fresh.keys() & shared.keys()), "pool both issued and borrowed")
    effective = dict(fresh)
    parents = {}
    for role, ref in shared.items():
        pin = sha(ref["registration_sha256"])
        if pin not in parents:
            parents[pin] = load_parent(pin)
        parent = parents[pin]
        require(
            parent["schema"] == "football-f1-host-registration/v1"
            and parent["status"] == "registered"
            and parent["scope"] == "f1-production"
            and ref["role"] in parent["namespace"],
            "borrowed pool is not an original production allocation",
        )
        span = parent["namespace"][ref["role"]]
        require(
            (role in spec["physical_ids"]) == (span in parent["physical_ids"].values()),
            "physical/RNG pool role mismatch",
        )
        effective[role] = span
    if effective:
        checked_spans(effective)
    require(
        all(effective.get(role) == span for role, span in spec["physical_ids"].items()),
        "unbound physical pool",
    )
    for cell in spec["cells"].values():
        for row in cell["schedule"]:
            require(
                any(
                    lo <= row["physical_id"] < hi
                    for lo, hi in spec["physical_ids"].values()
                ),
                "assignment outside physical pool",
            )
    return effective


def machine_binding(registry_id):
    """Local attestation for trusted custodians. Publish only the per-registry digest."""
    if sys.platform == "darwin":
        raw = subprocess.check_output(
            ["ioreg", "-rd1", "-c", "IOPlatformExpertDevice", "-a"], timeout=10
        )
        identity = plistlib.loads(raw)[0]["IOPlatformUUID"]
    elif sys.platform == "win32":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SOFTWARE\Microsoft\Cryptography",
            0,
            winreg.KEY_READ | winreg.KEY_WOW64_64KEY,
        ) as k:
            identity = winreg.QueryValueEx(k, "MachineGuid")[0]
    else:
        identity = Path("/etc/machine-id").read_text().strip()
    require(
        isinstance(identity, str) and len(identity) >= 16,
        "missing persistent machine identity",
    )
    return digest(canonical([sha(registry_id), identity]))


class Registry:
    """Trusted operator supplies the independently provisioned store identity."""

    def __init__(self, path, identity):
        self.path = Path(path).resolve(strict=True)
        self.identity = sha(identity)
        with self.transaction() as db:
            require(
                db.execute("select value from identity").fetchall() == [(identity,)],
                "wrong central registry",
            )

    @classmethod
    def initialize(cls, path, identity, excluded):
        sha(identity)
        # Explicit provisioning only. Ordinary opens must never create a fresh registry.
        with Path(path).open("xb"):
            pass
        db = sqlite3.connect(path)
        try:
            with db:
                db.executescript(
                    """
                CREATE TABLE identity(value TEXT PRIMARY KEY);
                CREATE TABLE hosts(host TEXT PRIMARY KEY, binding TEXT UNIQUE, folder TEXT);
                CREATE TABLE issues(allocation TEXT PRIMARY KEY, record TEXT UNIQUE, host TEXT, runtime TEXT, scope TEXT);
                CREATE TABLE spans(allocation TEXT, lo INTEGER, hi INTEGER);
                CREATE TABLE claims(allocation TEXT PRIMARY KEY, claim_id TEXT UNIQUE, host TEXT, release TEXT, grant_sha TEXT);
                CREATE TABLE live(host TEXT PRIMARY KEY, claim_id TEXT UNIQUE);
                CREATE TABLE dead(claim_id TEXT PRIMARY KEY, supervisor_sha TEXT, elapsed REAL);
                """
                )
                db.execute("insert into identity values (?)", (identity,))
                for lo, hi in excluded:
                    integer(lo)
                    integer(hi, lo + 1)
                    db.execute("insert into spans values ('historical',?,?)", (lo, hi))
        finally:
            db.close()
        return cls(path, identity)

    @contextmanager
    def transaction(self):
        db = sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True)
        try:
            with db:
                db.execute("begin immediate")
                require(
                    db.execute("select value from identity").fetchall()
                    == [(self.identity,)],
                    "registry identity changed",
                )
                yield db
        finally:
            db.close()

    def mirror(self, registration, root, *, r7_sha256):
        require(registration.sha256 == sha(r7_sha256), "independent R7 pin")
        spec = json.loads(registration.verified_path(root).read_bytes())
        require(
            spec["schema"] == "football-f1-host-registration/v1"
            and spec["status"] == "registered"
            and spec["scope"] in ("manufactured", "f1-pilot", "f1-production"),
            "unissued or unknown registration scope",
        )
        identifier(spec["allocation"])
        require(spec["host_id"] in ("A", "B"), "unknown host")
        if spec["scope"] == "f1-pilot":
            from .pilot import check_issue

            check_issue(spec)
        production = spec["scope"] == "f1-production"
        spans = (
            checked_spans(spec["namespace"])
            if spec["namespace"] or not production
            else []
        )

        with self.transaction() as db:
            if production:
                # This additive table also supports an existing F1B registry. New
                # spans still go through the original conflict check and transaction.
                db.execute(
                    "CREATE TABLE IF NOT EXISTS stage_specs(record TEXT PRIMARY KEY, payload TEXT NOT NULL)"
                )
                integer(spec["worker_seconds"], 1)
                integer(spec["output_bytes_max"], 1)
                require(
                    spec["cells"]
                    and all(
                        c["format"] == "r7-native" and not c.get("fixture_clock_only")
                        for c in spec["cells"].values()
                    ),
                    "native stage cells required",
                )

                def load_parent(pin):
                    found = db.execute(
                        "select payload from stage_specs where record=?", (pin,)
                    ).fetchone()
                    require(found, "unknown production pool owner")
                    return json.loads(found[0])

                validate_pools(spec, load_parent)
                db.execute(
                    "insert into stage_specs values (?,?)",
                    (
                        registration.sha256,
                        canonical(
                            {
                                k: spec[k]
                                for k in (
                                    "schema",
                                    "status",
                                    "scope",
                                    "namespace",
                                    "physical_ids",
                                    "worker_seconds",
                                    "output_bytes_max",
                                )
                            }
                        ).decode(),
                    ),
                )
            for lo, hi in spans:
                require(
                    not db.execute(
                        "select 1 from spans where lo<? and hi>?", (hi, lo)
                    ).fetchone(),
                    "global namespace overlap",
                )
            db.execute(
                "insert into issues values(?,?,?,?,?)",
                (
                    spec["allocation"],
                    registration.sha256,
                    spec["host_id"],
                    sha(spec["runtime_sha256"]),
                    spec["scope"],
                ),
            )
            db.executemany(
                "insert into spans values(?,?,?)",
                [(spec["allocation"], a, b) for a, b in spans],
            )

    def grant(self, release, *, owner_sha256, review, root, live_review=None):
        # Pin comes from the direct owner through the R6 operator, outside the request.
        require(
            digest(canonical(release)) == sha(owner_sha256), "independent owner release"
        )
        require(
            release["schema"] == "football-f1-owner-release/v1"
            and release["owner_reference"].strip()
            and type(release["attempts"]) is int
            and release["attempts"] == 1,
            "one-shot release required",
        )
        qa = json.loads(review.verified_path(root).read_bytes())
        require(
            review.sha256 == release["resource_review_sha256"]
            and qa["schema"] == "football-f1-resource-readback/v1"
            and qa["snapshot_pass"] is True
            and qa["join_blockers"] == []
            and qa["host_id"] == release["host_id"]
            and qa["runtime"]["sha256"] == release["runtime_sha256"],
            "incomplete R6 preflight",
        )
        now = time.time()
        start, end = release["start_unix"], release["end_unix"]
        seconds = release["worker_seconds"]
        integer(seconds, 1)
        require(
            all(type(v) in (int, float) and math.isfinite(v) for v in (start, end))
            and start <= now
            and now + seconds <= end,
            "insufficient released window",
        )
        allocation = release["allocation"]
        host = release["host_id"]
        with self.transaction() as db:
            issue = db.execute(
                "select record,host,runtime,scope from issues where allocation=?",
                (allocation,),
            ).fetchone()
            require(
                issue
                and issue[:3]
                == (release["registration_sha256"], host, release["runtime_sha256"]),
                "registration and owner binding",
            )
            binding = folder = None
            maximum = 900
            if issue[3] == "f1-production":
                payload = db.execute(
                    "select payload from stage_specs where record=?", (issue[0],)
                ).fetchone()
                require(payload, "missing registered stage envelope")
                registered = json.loads(payload[0])
                maximum = registered["worker_seconds"]
            require(seconds <= maximum, "exceeds registered worker seconds")
            if issue[3] in ("f1-pilot", "f1-production"):
                from football_rl.research.final_contract import Artifact

                binding = sha(release["host_binding_sha256"])
                folder = release["host_root"]
                require(
                    folder
                    and qa["host_binding_sha256"] == binding
                    and qa["host_root"] == folder,
                    "host enrollment",
                )
                existing = db.execute(
                    "select binding,folder from hosts where host=?", (host,)
                ).fetchone()
                if existing is None:
                    db.execute(
                        "insert into hosts values(?,?,?)", (host, binding, folder)
                    )
                else:
                    require(existing == (binding, folder), "host enrollment changed")
                if live_review is not None:
                    current = json.loads(live_review.verified_path(root).read_bytes())
                    require(
                        current.get("schema") == qa["schema"]
                        and current["snapshot_pass"] is True
                        and current["join_blockers"] == []
                        and all(
                            current[k] == qa[k]
                            for k in (
                                "registration_sha256",
                                "runtime",
                                "host_root",
                                "host_id",
                                "host_binding_sha256",
                                "plan",
                            )
                        ),
                        "dispatch review binding",
                    )
                else:
                    current = qa
                if "registration_sha256" in current or issue[3] == "f1-production":
                    require(
                        current["registration_sha256"] == issue[0]
                        and current["registry_id"] == self.identity,
                        "stage preflight registration",
                    )
                runtime = json.loads(
                    Artifact(**current.get("live_runtime", current["runtime"]))
                    .verified_path(root)
                    .read_bytes()
                )
                age = now - datetime.fromisoformat(runtime["measured_utc"]).timestamp()
                require(
                    0 <= age <= 120 and runtime["ac_power"] is True,
                    "refresh live hardware review",
                )
                require(
                    qa["plan"]["sha256"] == release["plan_sha256"]
                    and release["registry_id"] == self.identity,
                    "release plan or registry",
                )
            token = uuid.uuid4().hex
            db.execute("insert into live values(?,?)", (host, token))
            grant = dict(
                claim_id=token,
                host_id=host,
                allocation=allocation,
                registration_sha256=release["registration_sha256"],
                release_sha256=owner_sha256,
                registry_id=self.identity,
                scope=issue[3],
                host_binding_sha256=binding,
                host_root=folder,
                start_unix=now,
                end_unix=now + seconds,
                runtime_sha256=release["runtime_sha256"],
            )

            if issue[3] == "f1-production":
                grant["output_bytes_max"] = registered["output_bytes_max"]
            db.execute(
                "insert into claims values(?,?,?,?,?)",
                (allocation, token, host, owner_sha256, digest(canonical(grant))),
            )
        return grant

    def close(self, grant, supervisor, root):
        evidence = json.loads(supervisor.verified_path(root).read_bytes())
        require(
            evidence["claim_id"] == grant["claim_id"]
            and evidence["host_id"] == grant["host_id"]
            and evidence["registration_sha256"] == grant["registration_sha256"]
            and evidence["release_sha256"] == grant["release_sha256"]
            and type(evidence["external_wall_seconds"]) in (int, float)
            and math.isfinite(evidence["external_wall_seconds"])
            and evidence["external_wall_seconds"] >= 0
            and evidence["process_group_empty"] is True
            and evidence["status"] in ("completed", "failed", "stopped"),
            "uncertain supervisor release",
        )
        with self.transaction() as db:
            require(
                db.execute(
                    "select claim_id from live where host=?", (grant["host_id"],)
                ).fetchone()
                == (grant["claim_id"],),
                "claim is not active",
            )
            require(
                db.execute(
                    "select grant_sha from claims where claim_id=?",
                    (grant["claim_id"],),
                ).fetchone()
                == (digest(canonical(grant)),),
                "modified grant at closure",
            )
            if grant["scope"] == "f1-pilot":
                from .pilot import host_overruns

                limits = json.loads(
                    Path(__file__).with_name("pilot-proposal.json").read_bytes()
                )["per_host"]
                actual = evidence["host_actual"]
                require(
                    actual["external_wall_seconds"] == evidence["external_wall_seconds"]
                    and host_overruns(actual, limits) == evidence["overruns"],
                    "missing host-level reconciliation",
                )
                require(
                    evidence["status"] != "completed" or not evidence["overruns"],
                    "pilot exceeded released envelope",
                )
            elif grant["scope"] == "f1-production":
                integer(evidence["new_bytes"])
                actual = evidence["host_actual"]
                seconds = evidence["external_wall_seconds"]
                written = evidence["new_bytes"]
                require(
                    actual["new_bytes"] == written
                    and actual["external_wall_seconds"] == seconds,
                    "production host debit disagreement",
                )
                over = [
                    k
                    for k, amount, limit in (
                        (
                            "external_wall_seconds",
                            seconds,
                            grant["end_unix"] - grant["start_unix"],
                        ),
                        ("new_bytes", written, grant["output_bytes_max"]),
                    )
                    if amount > limit
                ]
                require(
                    sorted(evidence["overruns"]) == sorted(over),
                    "production overrun reporting",
                )
                require(
                    evidence["status"] != "completed"
                    or (
                        not over
                        and evidence["exit_code"] == 0
                        and not evidence["errors"]
                    ),
                    "production stage exceeded envelope or failed",
                )
            db.execute(
                "insert into dead values(?,?,?)",
                (
                    grant["claim_id"],
                    supervisor.sha256,
                    evidence["external_wall_seconds"],
                ),
            )
            db.execute("delete from live where host=?", (grant["host_id"],))


def enter_worker(host_root, grant, *, host_id, grant_sha256):
    """Called once inside the foreground worker with a separately delivered R6 grant pin."""
    require(
        host_id == grant["host_id"] and digest(canonical(grant)) == sha(grant_sha256),
        "worker host/grant",
    )
    require(time.time() < grant["end_unix"], "expired worker grant")
    identifier(grant["allocation"])
    root = Path(host_root).resolve(strict=True)
    if grant["scope"] in ("f1-pilot", "f1-production"):
        require(
            str(root) == grant["host_root"]
            and machine_binding(grant["registry_id"]) == grant["host_binding_sha256"],
            "wrong physical worker or coordination root",
        )
    lock = root / "worker.lock"
    lock.mkdir()  # Never remove or steal a pre-existing lock, even on PID disappearance.
    claim = dict(grant, pid=os.getpid(), created=psutil.Process().create_time())
    write_new(lock / "identity.json", claim)
    write_new(root / (grant["allocation"] + ".spent.json"), claim)
    if grant["scope"] in ("f1-pilot", "f1-production"):
        # A fresh failure after acquisition consumes the claim and leaves the
        # uncertain lock in place for supervisor reconciliation.
        import torch
        from .inventory import THREADS

        battery = psutil.sensors_battery()
        require(
            battery is not None and battery.power_plugged is True,
            "AC confirmation at worker entry",
        )
        require(
            psutil.virtual_memory().available >= 3 * 2**30
            and shutil.disk_usage(root).free >= 8 * 2**30,
            "worker entry resources",
        )
        require(
            torch.get_num_threads() == torch.get_num_interop_threads() == 1
            and all(os.environ.get(k) == "1" for k in THREADS),
            "worker thread configuration",
        )
    return claim


def leave_worker(host_root, claim):
    """Worker exit acknowledgement; R6 separately proves process exit before central close."""
    root = Path(host_root)
    lock = root / "worker.lock"
    require(
        claim["pid"] == os.getpid()
        and claim["created"] == psutil.Process().create_time()
        and json.loads((lock / "identity.json").read_bytes()) == claim,
        "wrong worker identity",
    )
    write_new(root / (claim["allocation"] + ".exit.json"), claim)
    # Preserve the original lock evidence; a crash before rename leaves the host locked.
    lock.rename(root / (claim["allocation"] + ".closed"))
