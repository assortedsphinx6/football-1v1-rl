"""R6 single-authority scheduling primitive. Has no runner or scientific entry point.

Only the coordinator may open the central database on its local filesystem.
Hosts receive individually bound grants, never a writable replica of the database.
"""

from contextlib import contextmanager
from pathlib import Path
import json
import os
import sqlite3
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
                CREATE TABLE issues(allocation TEXT PRIMARY KEY, record TEXT UNIQUE, host TEXT);
                CREATE TABLE spans(allocation TEXT, lo INTEGER, hi INTEGER);
                CREATE TABLE claims(allocation TEXT PRIMARY KEY, claim_id TEXT UNIQUE, host TEXT, release TEXT);
                CREATE TABLE live(host TEXT PRIMARY KEY, claim_id TEXT UNIQUE);
                CREATE TABLE dead(claim_id TEXT PRIMARY KEY, supervisor_sha TEXT);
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
            and spec["scope"] in ("manufactured", "f1-pilot"),
            "unissued or production proposal",
        )
        identifier(spec["allocation"])
        require(spec["host_id"] in ("A", "B"), "unknown host")
        spans = checked_spans(spec["namespace"])
        with self.transaction() as db:
            for lo, hi in spans:
                require(
                    not db.execute(
                        "select 1 from spans where lo<? and hi>?", (hi, lo)
                    ).fetchone(),
                    "global namespace overlap",
                )
            db.execute(
                "insert into issues values(?,?,?)",
                (spec["allocation"], registration.sha256, spec["host_id"]),
            )
            db.executemany(
                "insert into spans values(?,?,?)",
                [(spec["allocation"], a, b) for a, b in spans],
            )

    def grant(self, release, *, owner_sha256, review, root):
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
            seconds <= 900
            and all(type(v) in (int, float) and math.isfinite(v) for v in (start, end))
            and start <= now
            and now + seconds <= end,
            "insufficient released window",
        )
        allocation = release["allocation"]
        host = release["host_id"]
        with self.transaction() as db:
            require(
                db.execute(
                    "select record,host from issues where allocation=?", (allocation,)
                ).fetchone()
                == (release["registration_sha256"], host),
                "registration and owner binding",
            )
            token = uuid.uuid4().hex
            db.execute("insert into live values(?,?)", (host, token))
            db.execute(
                "insert into claims values(?,?,?,?)",
                (allocation, token, host, owner_sha256),
            )
        return dict(
            claim_id=token,
            host_id=host,
            allocation=allocation,
            registration_sha256=release["registration_sha256"],
            release_sha256=owner_sha256,
            registry_id=self.identity,
            end_unix=now + seconds,
            runtime_sha256=release["runtime_sha256"],
        )

    def close(self, grant, supervisor, root):
        evidence = json.loads(supervisor.verified_path(root).read_bytes())
        require(
            evidence["claim_id"] == grant["claim_id"]
            and evidence["host_id"] == grant["host_id"]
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
            db.execute(
                "insert into dead values(?,?)", (grant["claim_id"], supervisor.sha256)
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
    lock = root / "worker.lock"
    lock.mkdir()  # Never remove or steal a pre-existing lock, even on PID disappearance.
    claim = dict(grant, pid=os.getpid(), created=psutil.Process().create_time())
    write_new(lock / "identity.json", claim)
    write_new(root / (grant["allocation"] + ".spent.json"), claim)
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
