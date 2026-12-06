"""Verify the append-only resource journal and emit a compact publishable snapshot."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
from zoneinfo import ZoneInfo

import schedule as q


def verify(rows):
    claims = {}
    live = None
    windows = {}
    consumption = {}
    granted = {}
    reservations = {}
    seen_ids = []
    for e in rows:
        kind = e["kind"]
        if kind == "window":
            lane = e["lane"]
            q.require(lane not in windows, "duplicate window")
            windows[lane] = e
            consumption[lane] = 0
        elif kind == "grant":
            g = e["grant"]
            job = g["job"]
            q.require(job == e["job"] and job not in granted, "duplicate grant")
            granted[job] = g
            r = g["reviewed_reservation"]
            file = q.BASE / "reservations" / g["reservation"]
            q.require(
                q.digest(file.read_bytes()) == g["reservation_sha256"]
                and q.read(file) == r,
                "R7 pin",
            )
            root = q.WORKSPACE / r["checkout"]
            for rel, expected in r["files"].items():
                raw = subprocess.check_output(
                    ["git", "-C", root, "show", r["source_commit"] + ":" + rel]
                )
                q.require(
                    hashlib.sha256(raw).hexdigest() == expected, "pinned input " + rel
                )
            for key in ("physical_ids", "rng_domains"):
                for role, (start, stop) in r[key].items():
                    q.require(
                        type(start) is int and type(stop) is int and start < stop,
                        "invalid domain",
                    )
                    for prev_job, prev_role, a, b in seen_ids:
                        q.require(
                            prev_job == job or stop <= a or start >= b,
                            f"overlap with {prev_job}/{prev_role}",
                        )
                    seen_ids.append((job, role, start, stop))
            reservations[job] = dict(
                commit=r["source_commit"],
                reservation_sha256=g["reservation_sha256"],
                runner=r["runner"],
                argv=g["args"],
                cells=len(r["cells"]),
                cap_s=g["cap_s"],
                sealed_files=len(r["files"]),
            )
        elif kind == "acquire":
            key, job, lane = e["claim"], e["job"], e["lane"]
            q.require(
                live is None
                and key not in claims
                and job not in [c["job"] for c in claims.values()],
                "concurrent or repeated acquisition",
            )
            q.require(granted[job] == e["grant"], "ungranted claim")
            w = windows[lane]
            q.require(
                e["end_unix"] <= w["end"]
                and e["unix"] >= w["start"]
                and e["end_unix"] > e["unix"],
                "calendar window",
            )
            q.require(
                abs(e["remaining_worker_s"] - (w["budget_s"] - consumption[lane]))
                < 1e-6,
                "worker balance",
            )
            q.host_ok(e["host"], e["grant"]["reviewed_reservation"])
            live = key
            claims[key] = dict(
                job=job,
                lane=lane,
                claim=key,
                supervisor=e["owner"],
                acquire_unix=e["unix"],
                end_unix=e["end_unix"],
                available_ram=e["host"]["available_ram"],
                disk_free=e["host"]["disk_free"],
                calendar_remaining_s=e["calendar_s"],
                worker_remaining_s=e["remaining_worker_s"],
            )
        elif kind == "enter":
            q.require(
                live == e["claim"]
                and "worker" not in claims[live]
                and e["job"] == claims[live]["job"],
                "unowned or duplicate entry",
            )
            claims[live]["worker"] = e["worker"]
        elif kind == "release":
            q.require(
                live == e["claim"] and e["job"] == claims[live]["job"],
                "unowned release",
            )
            c = claims[live]
            if "worker" in c:
                q.require(e["worker_pid"] == c["worker"][0], "worker identity")
            q.require(e["lane"] == c["lane"] and e["elapsed_s"] >= 0, "invalid release")
            consumption[c["lane"]] += e["elapsed_s"]
            c.update(
                status=e["status"],
                exit_code=e["exit_code"],
                elapsed_s=e["elapsed_s"],
                within_cap=e["elapsed_s"] <= granted[c["job"]]["cap_s"],
            )
            live = None
    return dict(
        reservations=reservations,
        claims=list(claims.values()),
        open_claim=live,
        charged_s=consumption,
        remaining_s={
            lane: w["budget_s"] - consumption[lane] for lane, w in windows.items()
        },
    )


if __name__ == "__main__":
    with q.transaction():
        rows = q.events()
        head = q.STATE / "events" / f"{len(rows):08}.json"
        summary = verify(rows)
        summary.update(
            events=len(rows),
            head_sha256=q.digest(head.read_bytes()),
            as_of=datetime.now(ZoneInfo("America/Chicago")).isoformat(),
        )
    print(json.dumps(summary, indent=2))
