"""Parent process supervision and saved-file accounting for the terminal bridge."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import psutil
from results.final_readiness.claims import require
from results.final_readiness.pilot import host_overruns
from results.final_readiness.resources import read, verify_pairing, verify_receipt

from .final_contract import Artifact
from .final_join import usage_readback
from .final_jobs import DESIGN, PILOT, REPO, put
from .final_data import reference
from .protocol import canonical, digest, file_digest, safe_path


def group_exists(pid):
    try:
        os.killpg(pid, 0)
        return True
    except ProcessLookupError:
        return False


def stop_group(proc):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        until = time.monotonic() + 2
        while time.monotonic() < until:
            proc.poll()
            if not group_exists(proc.pid):
                break
            time.sleep(0.05)
    proc.wait(timeout=5)


def total_bytes(*roots):
    roots = set(p.resolve() for p in roots)
    total = 0
    for root in roots:
        if any(root.is_relative_to(other) for other in roots - {root}):
            continue
        for path in root.rglob("*"):
            try:
                if path.is_file() and not path.is_symlink():
                    total += path.stat().st_size
            except FileNotFoundError:
                # Atomic journal publication and lock archival can race a sample.
                continue
    return total


class SpawnFailure(Exception):
    """Failure before the operating system returned a worker process."""


def watchdog(argv, payload, log, remaining, check, env):
    """Own the child group until exit, including timeout, interrupts and watchdog failures."""
    start = time.monotonic()
    peak = 0
    reason = None
    if remaining <= 0:
        raise SpawnFailure("window expired before worker entry")
    try:
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=REPO,
            env=env,
            start_new_session=True,
        )
    except OSError as exc:
        raise SpawnFailure(str(exc)) from exc

    def interrupted(signum, frame):
        raise InterruptedError("supervisor received signal " + str(signum))

    handlers = {}
    try:
        for sig in (signal.SIGTERM, signal.SIGHUP):
            handlers[sig] = signal.signal(sig, interrupted)
        proc.stdin.write(canonical(payload))
        proc.stdin.close()
        handle = psutil.Process(proc.pid)
        while proc.poll() is None:
            if time.monotonic() - start >= remaining:
                raise TimeoutError("registered worker deadline")
            try:
                group = [handle] + handle.children(recursive=True)
                peak = max(
                    peak, sum(p.memory_info().rss for p in group if p.is_running())
                )
            except psutil.NoSuchProcess:
                pass
            check()
            time.sleep(0.2)
        check()
    except BaseException as exc:
        reason = f"{type(exc).__name__}: {exc}"
    finally:
        if group_exists(proc.pid):
            reason = reason or "worker left an active process group"
            stop_group(proc)
        for sig, original in handlers.items():
            signal.signal(sig, original)
    return dict(
        exit_code=proc.wait(),
        pid=proc.pid,
        process_group_empty=not group_exists(proc.pid),
        external_wall_seconds=time.monotonic() - start,
        external_peak_rss_bytes=peak,
        reason=reason,
    )


def audit_cells(root, reg, reg_ref, grant, ext):
    audits = {}
    retained = {}
    errors = {}
    sums = dict(
        train_steps=0,
        train_reset_attempts=0,
        supervised_batches=0,
        offline_batches=0,
        assessment_attempts=0,
        assessment_steps=0,
    )
    job = safe_path(root, "work/" + reg["allocation"])
    for name in reg["order"]:
        cell = reg["cells"][name]
        folder = job / name
        journal = folder / "usage.jsonl"
        current = {
            "entered": (job / (name + ".entry.json")).is_file(),
            "attempted": {},
            "completed": {},
            "pending": None,
        }
        retained[name] = current
        try:
            if current["entered"]:
                current["entry"] = asdict(reference(root, job / (name + ".entry.json")))
            events = (
                folder
                / "outputs"
                / ("final-events-" + digest(canonical(name)) + ".jsonl")
            )
            if events.is_file():
                current["factory_events"] = asdict(reference(root, events))
            if journal.exists():
                current["journal"] = asdict(reference(root, journal))
                raw = journal.read_bytes()
                end = raw.rfind(b"\n") + 1
                if end < len(raw):
                    current["torn_tail_sha256"] = digest(raw[end:])
                tried, done, pending = usage_readback(raw[:end])
                used, current_done = dict(tried.get(name, {})), dict(done.get(name, {}))
                current.update(attempted=used, completed=current_done, pending=pending)
                sums["train_steps"] += used.get("train_steps", 0)
                sums["supervised_batches"] += used.get("supervised_updates", 0)
                if cell["stage"] == "offline":
                    sums["offline_batches"] += used.get("offline_rows", 0) // 128
                if cell["stage"] == "training":
                    sums["train_reset_attempts"] += used.get("attempted_resets", 0)
                if cell["stage"] in ("assessment", "diagnostic"):
                    sums["assessment_attempts"] += used.get("attempted_resets", 0)
                    sums["assessment_steps"] += used.get(
                        "assessment_steps", 0
                    ) + used.get("diagnostic_steps", 0)
            path = safe_path(root, cell["receipt_path"])
            files = {
                p.name: file_digest(p)
                for p in path.parent.glob("*")
                if p.is_file() and p != path
            }
            current["native_files"] = files
            if not path.is_file():
                errors[name] = (
                    "no native receipt" if current["entered"] else "not entered"
                )
                continue
            receipt = reference(root, path)
            current["native_receipt"] = asdict(receipt)
            native = json.loads(path.read_bytes())
            source = {
                k: native[k]
                for k in (
                    "claim_id",
                    "cell",
                    "status",
                    "host_id",
                    "registration_sha256",
                    "release_sha256",
                    "resources",
                )
            }
            require(
                source["cell"] == name
                and current["entered"]
                and all(
                    native[k] == grant[k]
                    for k in (
                        "claim_id",
                        "host_id",
                        "registration_sha256",
                        "release_sha256",
                        "runtime_sha256",
                    )
                ),
                "unexpected native worker",
            )
            source.update(
                receipt_sha256=receipt.sha256,
                clock_basis="external-supervisor",
                native_files=files,
                external_wall_seconds=ext["external_wall_seconds"],
                external_peak_rss_bytes=ext["external_peak_rss_bytes"],
                usage=asdict(reference(root, journal)),
                pool_owners=reg["pool_owners"],
            )
            if "factory_events" in current:
                source["factory_events"] = current["factory_events"]
            sup = put(root, f"work/{reg['allocation']}/{name}/supervisor.json", source)
            qa = replay(root, reg_ref, receipt, sup)
            audits[name] = dict(
                qa=asdict(qa),
                supervisor=asdict(sup),
                receipt=asdict(receipt),
                registration=asdict(reg_ref),
            )
            if native["status"] != "completed":
                errors[name] = native["failure"]
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
    blocks = {}
    for name, entry in audits.items():
        cell = reg["cells"][name]
        if cell["stage"] in ("training", "offline") and name not in errors:
            qa = read(Artifact(**entry["qa"]), root)
            block = blocks.setdefault((cell["algorithm"], cell["block"]), {})
            block[cell["condition"]] = dict(cell, initial_tensors=qa["initial_tensors"])
    for key, block in blocks.items():
        pilot = reg["scope"] == "f1-pilot"
        if set(block) == set("BD" if pilot else "ABCD"):
            try:
                verify_pairing(block, complete_block=not pilot)
            except ValueError as exc:
                errors["pairing." + str(key)] = str(exc)
    return audits, retained, sums, errors


def replay(root, reg, receipt, sup):
    os.environ.update(
        F1_CUSTODY_ROOT=str(root),
        F1_SOURCE_CHECKOUT=str(REPO),
        F1_SUPERVISOR_PATH=sup.path,
        F1_SUPERVISOR_SHA256=sup.sha256,
    )
    return verify_receipt(receipt, reg)


def supervise(root, db, reg, ref, grant, *, live_review):
    folder = safe_path(root, "work/" + reg["allocation"])
    folder.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    grant_age = max(0, time.time() - grant["start_unix"])
    trees = (root, Path(grant["host_root"]))
    base = total_bytes(*trees)
    grant_ref = put(root, f"work/{reg['allocation']}/grant.json", grant)
    cap = reg["output_bytes_max"]

    def check():
        if total_bytes(*trees) - base > cap:
            raise RuntimeError("registered output byte ceiling")
        if psutil.disk_usage(str(root)).free < 8 * 2**30:
            raise RuntimeError("disk reserve reached")

    payload = dict(
        root=str(root), database=str(db.path), registration=asdict(ref), grant=grant
    )
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join((str(REPO / "src"), str(REPO))),
        PYTHONDONTWRITEBYTECODE="1",
    )
    try:
        with (folder / "worker.log").open("xb") as log:
            ext = watchdog(
                [sys.executable, "-B", "-m", "football_rl.research.final_worker"],
                payload,
                log,
                grant["end_unix"] - time.time(),
                check,
                env,
            )
    except SpawnFailure as exc:
        ext = dict(
            exit_code=None,
            pid=None,
            process_group_empty=True,
            external_wall_seconds=time.monotonic() - started,
            external_peak_rss_bytes=0,
            reason=str(exc),
        )
    ext["external_wall_seconds"] = max(
        ext["external_wall_seconds"], grant_age + time.monotonic() - started
    )
    new_bytes = max(0, total_bytes(*trees) - base)
    audits, retained, actual, errors = audit_cells(root, reg, ref, grant, ext)
    actual.update(
        new_bytes=new_bytes, external_wall_seconds=ext["external_wall_seconds"]
    )
    overruns = (
        host_overruns(actual, PILOT["per_host"])
        if reg["scope"] == "f1-pilot"
        else [
            k
            for k, v, limit in (
                (
                    "external_wall_seconds",
                    actual["external_wall_seconds"],
                    reg["worker_seconds"],
                ),
                ("new_bytes", new_bytes, cap),
            )
            if v > limit
        ]
    )
    ok = (
        ext["exit_code"] == 0
        and not ext["reason"]
        and not errors
        and not overruns
        and ext["process_group_empty"]
    )
    closure = dict(
        **ext,
        grant=asdict(grant_ref),
        dispatch_review=asdict(live_review),
        worker_log=asdict(reference(root, folder / "worker.log")),
        claim_id=grant["claim_id"],
        host_id=grant["host_id"],
        registration_sha256=ref.sha256,
        release_sha256=grant["release_sha256"],
        status="completed" if ok else "failed",
        host_actual=actual,
        new_bytes=new_bytes,
        overruns=overruns,
        cells=audits,
        attempts=retained,
        errors=errors,
        registration=asdict(ref),
    )
    out = put(root, f"work/{reg['allocation']}/closure.json", closure)
    if ext["process_group_empty"]:
        # Preserve an interrupted process's exact lock only after matching identity and proving group exit.
        host = Path(grant["host_root"])
        lock = host / "worker.lock"
        if lock.exists():
            original = json.loads((lock / "identity.json").read_bytes())
            require(
                original["claim_id"] == grant["claim_id"]
                and original["pid"] == ext["pid"],
                "uncertain lock owner",
            )
            lock.rename(host / (grant["allocation"] + ".interrupted"))
        db.close(grant, out, root)
    return out
