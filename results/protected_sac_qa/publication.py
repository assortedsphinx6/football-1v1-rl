"""Compare a pinned R2 publication with R6's completed local allocation."""

import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import zipfile

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
EMPIRICAL = "results/r2_wave2/auxiliary/empirical"
RAW = WORKSPACE / "football-1v1-rl-r2-sac-protected/artifacts/wave2-r2-auxiliary"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def verify(commit):
    repo = WORKSPACE / "football-1v1-rl-r2-sac-results"

    def blob(name):
        return subprocess.check_output(
            ["git", "-C", repo, "show", f"{commit}:{EMPIRICAL}/{name}"]
        )

    qa_bytes = (HERE.parent / "wave2_qa/receipts/r2-sac-long.json").read_bytes()
    qa = json.loads(qa_bytes)
    verified = blob("00000063-verified.json")
    require(
        blob("r6-qa.json") == qa_bytes
        and json.loads(verified)["qa_sha256"] == digest(qa_bytes)
        and verified
        == (
            WORKSPACE / "coordination/wave2/scheduler/events/00000063.json"
        ).read_bytes(),
        "R6 independent verification custody",
    )
    receipt = json.loads(blob("custody.json"))
    archive_bytes = blob("native_evidence.zip")
    require(digest(archive_bytes) == receipt["archive_sha256"], "archive digest")
    local = {p.relative_to(RAW).as_posix(): p for p in RAW.rglob("*") if p.is_file()}
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        names = archive.namelist()
        require(
            len(names) == len(local) == receipt["file_count"]
            and set(names) == local.keys() == receipt["members"].keys(),
            "archive census",
        )
        for name in names:
            raw = archive.read(name)
            require(
                raw == local[name].read_bytes()
                and receipt["members"][name]
                == dict(bytes=len(raw), sha256=digest(raw)),
                "archive member " + name,
            )
    native = digest(blob("complete.json"))
    require(native == qa["native_receipt_sha256"], "native completion")
    require(
        digest(blob("r7-registration.json")) == qa["reservation_sha256"]
        and digest(blob("preflight.json")) == qa["preflight_sha256"],
        "release gate custody",
    )
    for index, kind in enumerate(
        ("grant", "window", "acquire", "enter", "release"), 58
    ):
        label = f"{index:08d}"
        require(
            digest(blob(f"{label}-{kind}.json")) == qa["scheduler_event_sha256"][label],
            "scheduler event " + label,
        )
    report = json.loads(blob("readback.json"))
    for key in ("native_receipt_sha256", "totals", "passes", "screen"):
        require(report[key] == qa[key], "producer readback " + key)
    return dict(
        publication_commit=commit,
        archive_sha256=digest(archive_bytes),
        archive_bytes=len(archive_bytes),
        members_matched=len(local),
        native_receipt_sha256=native,
        readback_sha256=digest(blob("readback.json")),
        scheduler_events_matched=6,
        source=qa["source"],
        registration=qa["reservation_sha256"],
    )


if __name__ == "__main__":
    print(json.dumps(verify(sys.argv[1]), indent=2))
