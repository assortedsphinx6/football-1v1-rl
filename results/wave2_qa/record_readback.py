"""Attach a reviewed saved-evidence receipt to a released claim without overwriting it."""

import sys

import schedule as q


def record(job, sha):
    path = q.safe_file(q.HERE, "receipts/" + job + ".json")
    q.require(q.digest(path.read_bytes()) == sha, "QA receipt changed")
    report = q.read(path)
    q.require(report["job"] == job, "wrong QA job")
    with q.transaction():
        rows = q.events()
        (acquire,) = [e for e in rows if e.get("job") == job and e["kind"] == "acquire"]
        (release,) = [
            e
            for e in rows
            if e.get("claim") == acquire["claim"] and e["kind"] == "release"
        ]
        q.require(
            not any(e["kind"] == "verified" and e["job"] == job for e in rows),
            "duplicate verified receipt",
        )
        q.require(
            release["status"] == "finished" and release["exit_code"] == 0,
            "unsuccessful claim",
        )
        g = acquire["grant"]
        r = g["reviewed_reservation"]
        q.require(
            report["source"] == r["source_commit"]
            and report["reservation_sha256"] == g["reservation_sha256"],
            "QA source or registration",
        )
        native = q.WORKSPACE / r["checkout"] / r["receipt_path"]
        if job == "r4-cross":
            native = native / "completed.json"
        q.require(
            q.digest(native.read_bytes()) == report["native_receipt_sha256"],
            "scientific receipt changed",
        )
        info = {
            key: report[key]
            for key in (
                "reservation_sha256",
                "native_receipt_sha256",
                "manifest_sha256",
            )
            if key in report
        }
        q.append(
            "verified",
            job=job,
            claim=acquire["claim"],
            qa_sha256=sha,
            source_commit=r["source_commit"],
            **info,
        )


if __name__ == "__main__":
    record(*sys.argv[1:])
