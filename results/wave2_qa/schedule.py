"""R6 cooperative local scheduler. Only sealed foreground Python runners may enter."""

import contextlib
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import runpy
import signal
import subprocess
import sys
import time
import uuid

import psutil

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
BASE = WORKSPACE / "coordination/wave2"
STATE = BASE / "scheduler"
JOBS = {
    "r4-cross": 4,
    "r2-prefit": 2,
    "r2-ppo": 2,
    "r5-offline": 5,
    "r3-strategy": 3,
    "joint-ranking": 2,
    "r5-ranking": 5,
    "r2c": 2,
    "r2-sac-long": 2,
}
PRIORITY = list(JOBS)
SAC_SECONDS = 10800
SAC_SOURCE = "a109dde447affe57011562c3dc05c3c6fe88ed00"
SAC_SEAL = "16e87e03db5c3d819a83f275432ee41cf9a1948bc70310084361de918ff83128"
SAC_CUTOFF = datetime.fromisoformat("2026-12-06T23:59:00-06:00").timestamp()

SHORT_CAPS = {
    "r4-cross": 900,
    "r2-prefit": 420,
    "r2-ppo": 1100,
    "r5-offline": 3000,
    "r3-strategy": 600,
    "joint-ranking": 760,
    "r5-ranking": 600,
}
DEPENDENCIES = {"r5-ranking": {"r5-offline", "joint-ranking"}}

HISTORICAL = {
    "org.footballrl.d1-seed103-recovery-v1",
    "org.footballrl.c3-scientific-v1",
    "org.footballrl.demo-init-sac-v1",
}
THREADS = [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def git(root, *args):
    return subprocess.check_output(["git", "-C", root, *args], text=True).strip()


def fsync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextlib.contextmanager
def transaction():
    with (STATE / "mutex").open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX)
        yield


def events():
    log = []
    prev = None
    for i, p in enumerate(sorted((STATE / "events").glob("*.json")), 1):
        raw = p.read_bytes()
        row = json.loads(raw)
        require(
            p.name == f"{i:08}.json" and row["previous"] == prev,
            "journal gap or hash mismatch",
        )
        prev = digest(raw)
        log.append(row)
    return log


def append(kind, **data):
    # Caller holds transaction. A crash before link leaves only an uncommitted temp file.
    rows = events()
    d = STATE / "events"
    prev = digest((d / f"{len(rows):08}.json").read_bytes()) if rows else None
    tmp = d / ("." + uuid.uuid4().hex)
    with tmp.open("x") as f:
        json.dump(
            dict(kind=kind, previous=prev, unix=time.time(), **data),
            f,
            allow_nan=False,
            sort_keys=True,
        )
        f.flush()
        os.fsync(f.fileno())
    os.link(tmp, d / f"{len(rows)+1:08}.json")
    fsync_dir(d)
    tmp.unlink()


def ident(pid):
    p = psutil.Process(pid)
    return [pid, p.create_time()]


def inventory(exempt=()):
    jobs = {}
    for line in subprocess.check_output(["launchctl", "list"], text=True).splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[2].startswith("org.footballrl."):
            jobs[fields[2]] = fields[0]
    busy = []
    for p in psutil.process_iter(["pid", "name", "username"]):
        if (
            p.pid in {*exempt, os.getpid()}
            or p.info["username"] != psutil.Process().username()
        ):
            continue
        try:
            if "python" not in (p.info["name"] or "").lower():
                continue
            args = p.cmdline()
            if not (
                Path(p.cwd()).is_relative_to(WORKSPACE)
                or any(str(WORKSPACE) in a for a in args)
            ):
                continue
            # All project Python processes except identified scheduler calls and known static checks.
            if any(
                Path(a).name == "schedule.py"
                and (Path(p.cwd()) / a).resolve() == HERE / "schedule.py"
                for a in args
            ) or any(
                Path(a).name in ("pytest", "verify_published.py", "verify_evidence.py")
                for a in args
            ):
                continue
            busy.append(ident(p.pid))
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
    battery = psutil.sensors_battery()
    return dict(
        observed_unix=time.time(),
        ac=bool(battery and battery.power_plugged),
        available_ram=psutil.virtual_memory().available,
        disk_free=psutil.disk_usage(WORKSPACE).free,
        loaded=jobs,
        other_python=busy,
        cpu=subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
    )


class CapacityUnavailable(ValueError):
    """Pre-claim capacity is temporary. A consumed claim can never be retried."""


def host_ok(h, record):
    if not (
        h["cpu"] == "Apple M1"
        and h["ac"]
        and h["available_ram"] >= max(2**31, record["min_ram_bytes"])
        and h["disk_free"] >= max(2**31, record["min_disk_bytes"])
        and all(pid == "-" for pid in h["loaded"].values())
        and not h["other_python"]
    ):
        raise CapacityUnavailable("host busy or resource floor")


def safe_file(root, name):
    p = (root / name).resolve()
    require(
        p.is_relative_to(root.resolve()) and p.is_file(), "missing or out-of-scope file"
    )
    return p


def validate(g):
    job = g["job"]
    require(job in JOBS, "no owner-authorized resource envelope")
    base_name = f"football-1v1-rl-r{JOBS[job]}"
    checkout = g["reviewed_reservation"]["checkout"]
    allowed_checkouts = {base_name, base_name + "-wave2"}
    if job == "r2c":
        allowed_checkouts.add("football-1v1-rl-r2c-protected")
    if job == "r2-sac-long":
        allowed_checkouts = {"football-1v1-rl-r2-sac-protected"}
        require(
            g["commit"] == SAC_SOURCE
            and g["cap_s"] == SAC_SECONDS
            and g["runner"] == "results/r2_wave2/auxiliary/runner.py"
            and g["files"].get("results/r2_wave2/auxiliary/registration.json")
            == SAC_SEAL,
            "protected SAC source, seal or budget",
        )
    require(checkout in allowed_checkouts, "unexpected package worktree")
    root = WORKSPACE / checkout
    require(
        root.resolve() == root
        and git(root, "rev-parse", "--show-toplevel") == str(root),
        "worktree root mismatch",
    )
    require(
        git(root, "rev-parse", "HEAD") == g["commit"]
        and not git(root, "status", "--porcelain", "--untracked-files=no"),
        "checkout changed",
    )
    for name, sha in g["files"].items():
        require(
            digest(safe_file(root, name).read_bytes()) == sha, "sealed input mismatch"
        )
    require(
        g["registration"] in g["files"] and g["runner"] in g["files"],
        "unsealed registration or runner",
    )
    require(
        git(root, "ls-files", "--", g["runner"]) == g["runner"],
        "runner must be tracked",
    )
    require(
        g["reservation"] == g["job"] + ".registered.json", "R7 holds are never runnable"
    )
    reservation = safe_file(BASE / "reservations", g["reservation"]).read_bytes()
    require(digest(reservation) == g["reservation_sha256"], "R7 reservation mismatch")
    record = json.loads(reservation)
    if job == "r2-sac-long":
        preflight = WORKSPACE / "football-1v1-rl-r2-sac-results/results/r2_wave2/auxiliary/empirical/preflight.json"
        require(
            record["lane"] == "protected-sac"
            and record["argv"] == g["args"] == ["--mode", "execute", "--seal", SAC_SEAL]
            and record["package_preflight_sha256"] == digest(preflight.read_bytes())
            and not (root / "artifacts/wave2-r2-auxiliary").exists(),
            "protected SAC preflight, namespace or arguments changed",
        )
    require(
        record["schema"] == "football-wave2-reservation/v1"
        and record["status"] == "registered"
        and record["job"] == g["job"]
        and record["source_commit"] == g["commit"],
        "R7 record mismatch",
    )
    require(
        record == g["reviewed_reservation"], "R6 reviewed scope and R7 record disagree"
    )
    require(
        record["checkout"] == root.name
        and record["threads"] == 1
        and record["cap_s"] == g["cap_s"]
        and record["files"] == g["files"]
        and record["runner"] == g["runner"]
        and record["registration"] == g["registration"],
        "R7 runner, checkout or budget mismatch",
    )
    require(
        all(
            record[k] in record["files"]
            for k in ("config", "allowlist", "runner", "registration")
        ),
        "missing bound input",
    )
    require(
        all(
            k in record
            for k in (
                "physical_ids",
                "rng_domains",
                "pairing",
                "policy_rng",
                "shot_rng",
                "checkpoints",
            )
        )
        and record["cells"]
        and all(
            type(record[k]) is int and record[k] > 0
            for k in ("min_ram_bytes", "min_disk_bytes")
        ),
        "incomplete reservation",
    )
    if job == "r5-ranking":
        (verified,) = [
            e
            for e in events()
            if e["kind"] == "verified" and e["job"] == "joint-ranking"
        ]
        binding = record["prefix_replay"]
        require(
            not record["physical_ids"]
            and binding["reservation_sha256"] == verified["reservation_sha256"]
            and binding["manifest_sha256"] == verified["manifest_sha256"]
            and binding["producer_receipt_sha256"] == verified["native_receipt_sha256"]
            and binding["manifest_sha256"]
            in (
                record["files"].get(binding["manifest"]),
                record["checkpoints"].get(binding["manifest"]),
            ),
            "dependent replay differs from independently verified producer",
        )
    dest = (root / record["receipt_path"]).resolve()
    require(
        dest.is_relative_to(root) and not dest.exists(),
        "occupied or invalid package receipt",
    )
    require(
        g["foreground_cpu_only"] is True
        and g["owner_release"]
        and isinstance(g["args"], list)
        and all(isinstance(x, str) for x in g["args"]),
        "invalid foreground contract",
    )
    require(
        type(g["cap_s"]) is int
        and 5
        <= g["cap_s"]
        <= ({"r2c": 21600, "r2-sac-long": SAC_SECONDS} | SHORT_CAPS)[job],
        "invalid cap",
    )
    return root


def active(rows):
    claims = {e["claim"] for e in rows if e["kind"] == "acquire"}
    return claims - {e["claim"] for e in rows if e["kind"] == "release"}


def ready(rows):
    consumed = {e["job"] for e in rows if e["kind"] == "acquire"}
    accepted = {e["job"] for e in rows if e["kind"] == "verified"}
    return sorted(
        (
            e
            for e in rows
            if e["kind"] == "grant"
            and e["job"] not in consumed
            and DEPENDENCIES.get(e["job"], set()) <= accepted
        ),
        key=lambda e: PRIORITY.index(e["job"]),
    )


def grant(g):
    validate(g)
    with transaction():
        require(
            not any(
                e.get("job") == g["job"] and e["kind"] == "grant" for e in events()
            ),
            "duplicate grant",
        )
        append("grant", job=g["job"], grant=g)


def enter(token):
    with transaction():
        rows = events()
        require(active(rows) == {token}, "unowned worker slot")
        acq = next(e for e in rows if e["kind"] == "acquire" and e["claim"] == token)
        require(
            acq["owner"] == ident(os.getppid()) and os.getpid() == os.getpgrp(),
            "parent identity or process group",
        )
        require(
            not any(e.get("claim") == token and e["kind"] == "enter" for e in rows),
            "already entered",
        )
        require(time.time() < acq["end_unix"], "expired grant")
        g = acq["grant"]
        root = validate(g)
        host_ok(inventory([os.getppid()]), g["reviewed_reservation"])
        append("enter", job=g["job"], claim=token, worker=ident(os.getpid()))
    # Independent deadline remains armed even if the scheduling parent exits.
    # Package runners must preserve SIGALRM and stay in this foreground process group.
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.setitimer(signal.ITIMER_REAL, max(0.01, acq["end_unix"] - time.time() - 1))
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.chdir(root)
    sys.path.insert(0, str(root / "src"))
    runner = safe_file(root, g["runner"])
    sys.path.insert(0, str(runner.parent))
    sys.argv = [str(runner), *g["args"]]
    runpy.run_path(str(runner), run_name="__main__")


def sac_window(rows, wall, authority):
    require(
        not any(e.get("lane") == "protected-sac" for e in rows),
        "spent or uncertain SAC window",
    )
    require(
        wall + SAC_SECONDS <= SAC_CUTOFF,
        "full protected window cannot fit before cutoff",
    )
    return dict(
        lane="protected-sac",
        start=wall,
        end=wall + SAC_SECONDS,
        budget_s=SAC_SECONDS,
        hard_cutoff=SAC_CUTOFF,
        available_calendar_s=SAC_CUTOFF - wall,
        authority=authority,
    )


def run(job):
    with transaction():
        rows = events()
        require(not active(rows), "unreleased claim: reconcile externally; never steal")
        choices = ready(rows)
        require(
            choices and choices[0]["job"] == job,
            "job is held, consumed or lower priority",
        )
        g = choices[0]["grant"]
        validate(g)
        host = inventory()
        host_ok(host, g["reviewed_reservation"])
        wall = time.time()
        mono = time.monotonic()
        if job == "r2-sac-long":
            w = sac_window(rows, wall, g["owner_release"])
            lane = w["lane"]
            append("window", **w)
        else:
            lane = "long" if job == "r2c" else "short"
            w = next(e for e in rows if e["kind"] == "window" and e["lane"] == lane)
        spent = sum(
            e["elapsed_s"] for e in rows if e["kind"] == "release" and e["lane"] == lane
        )
        hard_s = min(g["cap_s"], w["end"] - wall, w["budget_s"] - spent)
        minimum = 11415 if job == "r2c" else g["cap_s"]
        require(
            w["start"] <= wall and hard_s >= minimum, "insufficient released exposure"
        )
        end = wall + hard_s
        token = uuid.uuid4().hex
        append(
            "acquire",
            lane=lane,
            claim=token,
            job=job,
            grant=g,
            owner=ident(os.getpid()),
            host=host,
            calendar_s=w["end"] - wall,
            remaining_worker_s=w["budget_s"] - spent,
            end_unix=end,
        )
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        PYTORCH_ENABLE_MPS_FALLBACK="0",
        PYTHONNOUSERSITE="1",
        **dict.fromkeys(THREADS, "1"),
    )
    child = subprocess.Popen(
        [sys.executable, str(HERE / "schedule.py"), "enter", token],
        env=env,
        start_new_session=True,
    )
    status = "finished"
    while child.poll() is None:
        if (
            max(time.time() - wall, time.monotonic() - mono) >= hard_s - 2
            or time.time() >= end - 2
        ):
            status = "timeout"
            os.killpg(child.pid, signal.SIGKILL)
            break
        power = psutil.sensors_battery()
        if (
            not (power and power.power_plugged)
            or psutil.virtual_memory().available < 2**30
            or psutil.disk_usage(WORKSPACE).free < 2**30
        ):
            status = "resource-stop"
            os.killpg(child.pid, signal.SIGKILL)
            break
        time.sleep(0.25)
    rc = child.wait()
    if rc == 0 and status == "finished":
        receipt = (
            WORKSPACE
            / g["reviewed_reservation"]["checkout"]
            / g["reviewed_reservation"]["receipt_path"]
        )
        if not receipt.exists():
            status = "missing-receipt"
    try:
        os.killpg(child.pid, 0)
    except ProcessLookupError:
        pass
    else:
        raise RuntimeError("live descendants: retained claim")
    with transaction():
        elapsed = max(time.time() - wall, time.monotonic() - mono)
        append(
            "release",
            claim=token,
            job=job,
            lane=lane,
            worker_pid=child.pid,
            elapsed_s=elapsed,
            status=status if not rc or status != "finished" else "failed",
            exit_code=rc,
        )
    return rc or int(status != "finished")


def dispatch_short():
    """Wait behind an identified active claimant and dispatch only reviewed short grants."""
    while True:
        with transaction():
            rows = events()
            window = next(
                e for e in rows if e["kind"] == "window" and e["lane"] == "short"
            )
            if time.time() >= window["end"]:
                return
            claims = active(rows)
            if claims:
                require(len(claims) == 1, "ambiguous active claims")
                acq = next(
                    e for e in rows if e["kind"] == "acquire" and e["claim"] in claims
                )
                require(
                    ident(acq["owner"][0]) == acq["owner"]
                    and time.time() < acq["end_unix"],
                    "uncertain active supervisor",
                )
                job = None
            else:
                eligible = ready(rows)
                if not eligible or eligible[0]["job"] not in SHORT_CAPS:
                    return
                job = eligible[0]["job"]
        if job:
            try:
                rc = run(job)
                print(f"Released {job} with exit {rc}", flush=True)
            except CapacityUnavailable:
                pass
        time.sleep(3)


def main():
    a = sys.argv[1:]
    if a[0] == "inspect":
        print(json.dumps(inventory(), indent=2))
    elif a[0] == "status":
        print(json.dumps(events(), indent=2))
    elif a[0] == "grant":
        grant(read(Path(a[1])))
    elif a[0] == "run":
        return run(a[1])
    elif a == ["dispatch-short"]:
        dispatch_short()
    elif a[0] == "wait-run":
        # Recheck only a pre-claim resource block. All other outcomes end this invocation.
        while True:
            try:
                return run(a[1])
            except CapacityUnavailable:
                rows = events()
                if a[1] == "r2-sac-long":
                    sac_window(rows, time.time(), "capacity recheck")
                require(
                    not any(e["kind"] == "acquire" and e["job"] == a[1] for e in rows),
                    "spent attempt",
                )
                require(
                    any(e["kind"] == "window" and e["end"] > time.time() for e in rows),
                    "window closed",
                )
                time.sleep(5)
    elif a[0] == "enter":
        enter(a[1])
    elif a[0] == "window":
        lane, start, end, receipt = a[1:]
        start, end = map(datetime.fromisoformat, (start, end))
        require(
            start.tzinfo
            and end.tzinfo
            and start < end
            and lane in ("short", "long")
            and (lane != "long" or (end - start).total_seconds() <= 21600)
            and receipt,
            "invalid window",
        )
        with transaction():
            require(
                not any(e["kind"] == "window" and e["lane"] == lane for e in events()),
                "window already registered",
            )
            append(
                "window",
                lane=lane,
                start=start.timestamp(),
                end=end.timestamp(),
                budget_s=10800 if lane == "short" else 21600,
                authority=receipt,
            )
    elif a == ["init"]:
        with transaction():
            require(not events(), "already initialized")
            for job in PRIORITY:
                append(
                    "queue", job=job, status="awaiting reservation, runner and release"
                )
    else:
        raise ValueError("unknown action")


if __name__ == "__main__":
    sys.exit(main())
